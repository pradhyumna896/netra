"""Automated tests for proximity object, face, pit, wall, and voice alert pipeline."""

from __future__ import annotations

import subprocess
import sys
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from audio_alerts import (
    PRIORITY_CRITICAL,
    PRIORITY_WARNING,
    ZONE_CAUTION,
    ZONE_DANGER,
    ZONE_SAFE,
    AlertEvent,
    AlertManager,
    format_held_object_alert,
    format_proximity_alert,
)
from config import DetectorConfig
from detectors import (
    DetectionItem,
    PitAndWallDetector,
    ProximityVisionPipeline,
    apply_person_relative_distances,
    classify_zone,
    detect_object_color,
    estimate_direction,
    estimate_face_distance_m,
    estimate_object_distance_m,
    is_object_held_or_touched,
    select_held_object,
    select_primary_threat,
)
from hud import render_hud
from main import generate_demo_frames


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class ProximityMathTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = DetectorConfig()

    def test_direction_bins(self) -> None:
        self.assertEqual(estimate_direction(100, 640), "left")
        self.assertEqual(estimate_direction(320, 640), "ahead")
        self.assertEqual(estimate_direction(540, 640), "right")

    def test_zone_thresholds(self) -> None:
        self.assertEqual(classify_zone(0.45, self.cfg), ZONE_DANGER)
        self.assertEqual(classify_zone(0.95, self.cfg), ZONE_CAUTION)
        self.assertEqual(classify_zone(2.0, self.cfg), ZONE_SAFE)

    def test_object_and_face_distance_scaling(self) -> None:
        far_dist = estimate_object_distance_m("person", (280, 140, 360, 320), (480, 640, 3), self.cfg)
        near_dist = estimate_object_distance_m("person", (40, 10, 600, 475), (480, 640, 3), self.cfg)
        self.assertGreater(far_dist, near_dist)
        self.assertLessEqual(near_dist, self.cfg.danger_dist_m)

        face_far = estimate_face_distance_m((300, 120, 340, 165), [(312, 138), (328, 138)], 640, self.cfg)
        face_near = estimate_face_distance_m((180, 40, 460, 360), [(260, 160), (380, 160)], 640, self.cfg)
        self.assertGreater(face_far, face_near)
        self.assertLessEqual(face_near, self.cfg.danger_dist_m)


class AudioAlertTests(unittest.TestCase):
    def test_cooldown_and_escalation(self) -> None:
        clock = FakeClock()
        spoken: list[tuple[str, bool]] = []

        def fake_speak(msg: str, interrupt: bool) -> bool:
            spoken.append((msg, interrupt))
            return True

        mgr = AlertManager(
            enabled=True,
            critical_cooldown_s=4.5,
            warning_cooldown_s=6.0,
            speak_fn=fake_speak,
            clock_fn=clock,
        )
        try:
            warn_evt = AlertEvent(key="pit", message="Caution pit", priority=PRIORITY_WARNING, zone=ZONE_CAUTION)
            crit_evt = AlertEvent(key="pit", message="Warning! Pit very near ahead! Stop!", priority=PRIORITY_CRITICAL, zone=ZONE_DANGER)

            self.assertTrue(mgr.submit(warn_evt))
            time.sleep(0.05)
            clock.advance(1.0)
            self.assertFalse(mgr.submit(warn_evt))
            self.assertTrue(mgr.submit(crit_evt))
            time.sleep(0.05)
            clock.advance(1.5)
            self.assertFalse(mgr.submit(crit_evt))
            clock.advance(4.6)
            self.assertTrue(mgr.submit(crit_evt))

            time.sleep(0.15)
            self.assertGreaterEqual(len(spoken), 3)
            self.assertEqual(spoken[0], ("Caution pit", False))
            self.assertEqual(spoken[1][1], True)
        finally:
            mgr.close()

    def test_format_alerts_only_when_very_near(self) -> None:
        # CAUTION and SAFE should NOT produce voice warnings
        self.assertIsNone(format_proximity_alert("person", "person", ZONE_CAUTION, "ahead", 1.0))
        self.assertIsNone(format_proximity_alert("wall", "wall", ZONE_CAUTION, "ahead", 0.9))
        self.assertIsNone(format_proximity_alert("object", "chair", ZONE_SAFE, "left", 2.5))

        # Wall > 0.75m should NOT alert
        self.assertIsNone(format_proximity_alert("wall", "wall", ZONE_DANGER, "ahead", 0.90))

        # Wall at 0.70m (and <= 0.75m) alerts
        wall_evt = format_proximity_alert("wall", "wall", ZONE_DANGER, "ahead", 0.70)
        self.assertIsNotNone(wall_evt)
        assert wall_evt is not None
        self.assertIn("wall", wall_evt.message.lower())

        # Table at 0.70m alerts
        table_evt = format_proximity_alert("object", "table", ZONE_DANGER, "ahead", 0.70)
        self.assertIsNotNone(table_evt)
        assert table_evt is not None
        self.assertIn("table", table_evt.message.lower())

        # Person or face very near alerts with "Person very near"
        face_evt = format_proximity_alert("face", "face", ZONE_DANGER, "ahead", 0.45)
        person_evt = format_proximity_alert("object", "person", ZONE_DANGER, "left", 0.50)
        self.assertIsNotNone(face_evt)
        self.assertIsNotNone(person_evt)
        assert face_evt is not None and person_evt is not None
        self.assertIn("Person very near", face_evt.message)
        self.assertIn("Person very near", person_evt.message)

        pit_evt = format_proximity_alert("pit", "pit", ZONE_DANGER, "ahead", 0.45)
        self.assertIsNotNone(pit_evt)
        assert pit_evt is not None
        self.assertEqual(pit_evt.priority, PRIORITY_CRITICAL)
        self.assertIn("Pit", pit_evt.message)

    def test_format_held_object_alert(self) -> None:
        pencil_evt = format_held_object_alert("pencil", "grey")
        self.assertIsNotNone(pencil_evt)
        assert pencil_evt is not None
        self.assertEqual(pencil_evt.message, "That's pencil, colour grey.")

        chair_evt = format_held_object_alert("chair", "black")
        self.assertIsNotNone(chair_evt)
        assert chair_evt is not None
        self.assertEqual(chair_evt.message, "That's chair, colour black.")

        self.assertIsNone(format_held_object_alert("person", "grey"))


class ColorAndHoldDetectionTests(unittest.TestCase):
    def test_detect_object_color_on_pencil_and_chair(self) -> None:
        # White wall background with a grey pencil drawn diagonally inside bbox
        frame = np.full((480, 640, 3), (240, 240, 240), dtype=np.uint8)
        cv2.line(frame, (250, 200), (380, 270), (120, 120, 120), 14)
        self.assertEqual(detect_object_color(frame, (245, 190, 385, 280)), "grey")

        # Blue book on desk
        frame2 = np.full((480, 640, 3), (225, 225, 220), dtype=np.uint8)
        cv2.rectangle(frame2, (200, 150), (360, 320), (200, 60, 30), -1)  # BGR blue
        self.assertEqual(detect_object_color(frame2, (200, 150, 360, 320)), "blue")

        # Red pen
        frame3 = np.full((480, 640, 3), (235, 235, 235), dtype=np.uint8)
        cv2.rectangle(frame3, (280, 140), (305, 340), (30, 30, 220), -1)  # BGR red
        self.assertEqual(detect_object_color(frame3, (275, 135, 310, 345)), "red")

    def test_hold_and_touch_logic(self) -> None:
        frame = np.full((480, 640, 3), (230, 230, 230), dtype=np.uint8)
        person_box = (120, 40, 420, 470)

        # Pencil overlapping person box -> held
        pencil = DetectionItem("object", "pencil", 0.7, (280, 190, 390, 240), 0.7, 0.7, ZONE_CAUTION, "ahead", color="grey")
        self.assertTrue(is_object_held_or_touched(pencil, [person_box], frame))

        # Far chair NOT overlapping person -> NOT touched
        far_chair = DetectionItem("object", "chair", 0.8, (490, 220, 620, 430), 2.1, 0.15, ZONE_SAFE, "right", color="black")
        self.assertFalse(is_object_held_or_touched(far_chair, [person_box], frame))

        # Chair overlapping person at close range -> touched
        near_chair = DetectionItem("object", "chair", 0.8, (180, 240, 410, 470), 0.9, 0.6, ZONE_CAUTION, "ahead", color="black")
        self.assertTrue(is_object_held_or_touched(near_chair, [person_box], frame))

        pencil.is_held = True
        near_chair.is_held = True
        chosen = select_held_object([near_chair, pencil])
        self.assertIsNotNone(chosen)
        assert chosen is not None
        self.assertEqual(chosen.label, "pencil")

    def test_custom_world_model_has_requested_classes(self) -> None:
        cfg = DetectorConfig()
        pipeline = ProximityVisionPipeline(cfg)
        names = set(pipeline.object_detector.model.names.values())
        for expected in ("pencil", "pen", "book", "computer", "chair"):
            self.assertIn(expected, names)


class PitAndWallDetectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = DetectorConfig()
        self.detector = PitAndWallDetector()

    @staticmethod
    def _make_textured_floor_with_pit(pit_cy: int, pit_rx: int, pit_ry: int) -> np.ndarray:
        frame = np.full((480, 640, 3), (190, 192, 185), dtype=np.uint8)
        frame[:220, :] = (210, 215, 220)
        for gx in range(0, 640, 40):
            cv2.line(frame, (gx, 220), (gx, 480), (160, 160, 155), 1)
        for gy in range(220, 480, 32):
            cv2.line(frame, (0, gy), (640, gy), (160, 160, 155), 1)
        cv2.rectangle(frame, (40, 50), (200, 180), (110, 130, 145), 3)
        cv2.ellipse(frame, (320, pit_cy), (pit_rx, pit_ry), 0, 0, 360, (15, 15, 18), -1)
        return frame

    def test_detects_approaching_pit(self) -> None:
        far_frame = self._make_textured_floor_with_pit(pit_cy=290, pit_rx=48, pit_ry=24)
        near_frame = self._make_textured_floor_with_pit(pit_cy=425, pit_rx=115, pit_ry=52)

        far_hazards = [h for h in self.detector.detect(far_frame, self.cfg, [], is_single_image=True) if h.kind == "pit"]
        near_hazards = [h for h in self.detector.detect(near_frame, self.cfg, [], is_single_image=True) if h.kind == "pit"]

        self.assertTrue(len(far_hazards) >= 1)
        self.assertTrue(len(near_hazards) >= 1)
        self.assertEqual(near_hazards[0].zone, ZONE_DANGER)
        self.assertLess(near_hazards[0].distance_m or 99.0, far_hazards[0].distance_m or 99.0)

    def test_object_mask_prevents_false_pit(self) -> None:
        frame = self._make_textured_floor_with_pit(pit_cy=390, pit_rx=70, pit_ry=35)
        masked_obj = DetectionItem(
            kind="object",
            label="suitcase",
            confidence=0.9,
            bbox=(230, 330, 410, 445),
            distance_m=1.0,
            proximity_score=0.6,
            zone=ZONE_CAUTION,
            direction="ahead",
        )
        pits = [h for h in self.detector.detect(frame, self.cfg, [masked_obj], is_single_image=True) if h.kind == "pit"]
        self.assertEqual(len(pits), 0)

    def test_close_wall_only_at_0_3_to_0_5m_and_no_false_positive(self) -> None:
        # Normal room / scene with wall details should NOT trigger close-wall
        scene = np.full((480, 640, 3), (200, 200, 200), dtype=np.uint8)
        for i in range(40, 600, 40):
            cv2.rectangle(scene, (i, 60), (i + 25, 420), (40, 80, 140), 2)
        scene_hazards = [h for h in self.detector.detect(scene, self.cfg, [], is_single_image=True) if h.kind == "wall"]
        self.assertEqual(len(scene_hazards), 0)

        # Flat wall with a person/face visible should NOT trigger close-wall
        wall = np.full((480, 640, 3), (175, 172, 168), dtype=np.uint8)
        person_obj = DetectionItem("object", "person", 0.9, (220, 80, 420, 450), 1.0, 0.6, ZONE_CAUTION, "ahead")
        for _ in range(self.cfg.wall_confirm_frames):
            with_person = self.detector.detect(wall, self.cfg, [person_obj], is_single_image=False)
            self.assertEqual([h for h in with_person if h.kind == "wall"], [])

        # Flat close wall (<= 0.75m) with no objects/faces SHOULD trigger after confirm frames
        detected = []
        for _ in range(self.cfg.wall_confirm_frames):
            detected = [h for h in self.detector.detect(wall, self.cfg, [], is_single_image=False) if h.kind == "wall"]
        self.assertEqual(len(detected), 1)
        self.assertEqual(detected[0].zone, ZONE_DANGER)
        self.assertIsNotNone(detected[0].distance_m)
        assert detected[0].distance_m is not None
        self.assertLessEqual(detected[0].distance_m, 0.75)
        self.assertGreaterEqual(detected[0].distance_m, 0.30)


class EndToEndPipelineTests(unittest.TestCase):
    def test_pipeline_demo_frames_and_hud(self) -> None:
        cfg = DetectorConfig(enable_voice=False)
        pipeline = ProximityVisionPipeline(cfg)

        seen_pit = False
        seen_wall = False
        for idx, frame in enumerate(generate_demo_frames(total_frames=160)):
            if idx < 80 and idx % 4 != 0:
                continue
            analysis = pipeline.analyze(frame)
            hud = render_hud(frame, analysis, cfg, fps=20.0, last_spoken="Test")
            self.assertEqual(hud.shape, frame.shape)
            for h in analysis.hazards:
                if h.kind == "pit":
                    seen_pit = True
                if h.kind == "wall":
                    seen_wall = True

        self.assertTrue(seen_pit, "Expected synthetic demo to detect approaching pit")
        self.assertTrue(seen_wall, "Expected synthetic demo to detect close wall")

    def test_cli_demo_headless_exits_cleanly(self) -> None:
        root = Path(__file__).resolve().parent.parent
        proc = subprocess.run(
            [
                sys.executable,
                "main.py",
                "--demo",
                "--no-gui",
                "--no-voice",
                "--max-frames",
                "12",
            ],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_select_primary_threat_prioritizes_danger_pit(self) -> None:
        items = [
            DetectionItem("object", "chair", 0.8, (10, 10, 50, 50), 1.0, 0.5, ZONE_CAUTION, "left"),
            DetectionItem("pit", "pit", 0.85, (200, 360, 420, 460), 0.45, 0.9, ZONE_DANGER, "ahead"),
        ]
        primary = select_primary_threat(items)
        self.assertIsNotNone(primary)
        assert primary is not None
        self.assertEqual(primary.kind, "pit")


class PersonToObjectDistanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = DetectorConfig()

    def test_distances_measured_from_person_to_objects(self) -> None:
        # Person at Z=2.2m (far from camera), bottle near camera at Z=0.45m, chair right beside person at Z=2.25m
        person = DetectionItem("object", "person", 0.9, (250, 120, 390, 420), 2.20, 0.1, ZONE_SAFE, "ahead")
        own_face = DetectionItem("face", "face", 0.9, (295, 130, 345, 190), 2.15, 0.1, ZONE_SAFE, "ahead")
        near_cam_bottle = DetectionItem("object", "bottle", 0.85, (300, 300, 340, 430), 0.45, 0.9, ZONE_DANGER, "ahead")
        beside_chair = DetectionItem("object", "chair", 0.85, (405, 210, 520, 420), 2.25, 0.1, ZONE_SAFE, "right")

        ref, mode = apply_person_relative_distances(
            [person, near_cam_bottle, beside_chair],
            [own_face],
            [],
            (480, 640, 3),
            self.cfg,
        )
        self.assertEqual(mode, "person")
        self.assertIs(ref, person)
        self.assertTrue(person.is_reference_person)
        self.assertTrue(own_face.is_reference_person)

        # Bottle near camera is ~1.6m away from person -> NOT DANGER
        self.assertIsNotNone(near_cam_bottle.distance_m)
        assert near_cam_bottle.distance_m is not None
        self.assertGreater(near_cam_bottle.distance_m, 1.3)
        self.assertEqual(near_cam_bottle.zone, ZONE_SAFE)

        # Chair beside person (~0.48m away from person) -> DANGER
        self.assertIsNotNone(beside_chair.distance_m)
        assert beside_chair.distance_m is not None
        self.assertLessEqual(beside_chair.distance_m, self.cfg.danger_dist_m)
        self.assertEqual(beside_chair.zone, ZONE_DANGER)
        self.assertEqual(beside_chair.direction, "right")

        # Primary threat is the chair next to the person, NOT the reference person or their face
        primary = select_primary_threat([person, own_face, near_cam_bottle, beside_chair])
        self.assertIs(primary, beside_chair)

    def test_person_to_person_and_held_object_exclusion(self) -> None:
        user = DetectionItem("object", "person", 0.92, (200, 80, 420, 460), 1.80, 0.3, ZONE_SAFE, "ahead")
        other_person = DetectionItem("object", "person", 0.88, (30, 100, 210, 450), 1.85, 0.3, ZONE_SAFE, "left")
        held_pencil = DetectionItem("object", "pencil", 0.75, (280, 220, 360, 250), 1.75, 0.3, ZONE_SAFE, "ahead", color="grey", is_held=True)

        apply_person_relative_distances([user, other_person, held_pencil], [], [], (480, 640, 3), self.cfg)

        self.assertTrue(user.is_reference_person)
        self.assertFalse(other_person.is_reference_person)
        self.assertEqual(other_person.zone, ZONE_DANGER)
        self.assertEqual(other_person.direction, "left")

        # Held pencil should NOT steal primary_threat from the approaching second person
        primary = select_primary_threat([user, other_person, held_pencil])
        self.assertIs(primary, other_person)

    def test_table_at_0_7m_triggers_danger_warning_not_hold(self) -> None:
        frame = np.full((480, 640, 3), (230, 230, 230), dtype=np.uint8)
        user = DetectionItem("object", "person", 0.9, (220, 100, 400, 450), 1.80, 0.3, ZONE_SAFE, "ahead")
        table = DetectionItem("object", "table", 0.85, (180, 260, 460, 470), 1.15, 0.5, ZONE_CAUTION, "ahead")
        self.assertFalse(is_object_held_or_touched(table, [user.bbox], frame))

        apply_person_relative_distances([user, table], [], [], (480, 640, 3), self.cfg)
        self.assertIsNotNone(table.distance_m)
        assert table.distance_m is not None
        self.assertLessEqual(table.distance_m, 0.75)
        self.assertEqual(table.zone, ZONE_DANGER)
        primary = select_primary_threat([user, table])
        self.assertIs(primary, table)


if __name__ == "__main__":
    unittest.main()
