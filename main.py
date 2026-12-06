"""Main entry point for real-time Object, Face, Pit & Wall Proximity Voice Alert System."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from audio_alerts import AlertManager, format_held_object_alert, format_proximity_alert
from config import DEFAULT_YOLO_MODEL, DEFAULT_YUNET_MODEL, DetectorConfig
from detectors import ProximityVisionPipeline
from hud import render_hud


def resize_preserve_aspect(frame: np.ndarray, target_width: int) -> np.ndarray:
    """Resize frame to target_width while preserving aspect ratio."""
    h, w = frame.shape[:2]
    if target_width <= 0 or w == target_width:
        return frame
    scale = target_width / float(w)
    new_h = max(32, int(round(h * scale)))
    return cv2.resize(frame, (target_width, new_h), interpolation=cv2.INTER_LINEAR)


def generate_demo_frames(total_frames: int = 240, width: int = 640, height: int = 480) -> Iterator[np.ndarray]:
    """Generate a multi-phase synthetic car/pedestrian/pit/wall demo stream."""
    for idx in range(total_frames):
        frame = np.full((height, width, 3), (195, 195, 185), dtype=np.uint8)

        # Phase 1 (0..79): Approach a dark pit on textured floor
        if idx < 80:
            # Textured floor + sky/wall background
            frame[:220, :] = (210, 215, 220)
            for gx in range(0, width, 40):
                cv2.line(frame, (gx, 220), (gx, height), (175, 175, 165), 1)
            for gy in range(220, height, 32):
                cv2.line(frame, (0, gy), (width, gy), (175, 175, 165), 1)
            cv2.rectangle(frame, (40, 60), (180, 190), (140, 160, 170), 2)

            progress = idx / 79.0
            pit_cy = int(265 + progress * 165)
            pit_rx = int(38 + progress * 85)
            pit_ry = int(18 + progress * 48)
            cv2.ellipse(frame, (width // 2, pit_cy), (pit_rx, pit_ry), 0, 0, 360, (18, 18, 22), -1)
            cv2.ellipse(frame, (width // 2, pit_cy), (pit_rx + 3, pit_ry + 2), 0, 0, 360, (95, 90, 85), 2)
            cv2.putText(frame, "DEMO 1: APPROACHING PIT", (18, height - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 2)

        # Phase 2 (80..159): Move very near to a wall
        elif idx < 160:
            t = (idx - 80) / 79.0
            if t < 0.35:
                # Wall still has visible edges/doorframe
                cv2.rectangle(frame, (90, 40), (550, 440), (165, 165, 155), -1)
                cv2.rectangle(frame, (150, 70), (490, 430), (120, 110, 100), 4)
            else:
                # Very close to flat wall
                shade = int(175 - 20 * math.sin(t * 3.0))
                frame[:, :] = (shade, shade - 4, shade - 8)
            cv2.putText(frame, "DEMO 2: VERY CLOSE TO WALL", (18, height - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 30, 160), 2)

        # Phase 3 (160..239): Clear hallway / road + approaching synthetic face-like target
        else:
            t = (idx - 160) / 79.0
            frame[:220, :] = (218, 222, 225)
            for gx in range(0, width, 45):
                cv2.line(frame, (gx, 220), (gx, height), (170, 170, 165), 1)
            # Draw stylized geometric scene so path is safe
            cv2.line(frame, (0, 220), (width, 220), (110, 110, 110), 2)
            # Small distant box on the side
            sx = int(500 - 40 * t)
            cv2.rectangle(frame, (sx, 160), (sx + 50, 220), (60, 130, 180), -1)
            cv2.putText(frame, "DEMO 3: CLEAR PATH (SAFE)", (18, height - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 120, 20), 2)

        yield frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-Time Object, Face, Pit & Wall Proximity Voice Alert System"
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Camera index (e.g. 0), video file path, or image file path",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in pit & wall alert demo")
    parser.add_argument("--yolo-model", type=Path, default=DEFAULT_YOLO_MODEL, help="Path to YOLO model (.pt)")
    parser.add_argument("--face-model", type=Path, default=DEFAULT_YUNET_MODEL, help="Path to YuNet ONNX face model")
    parser.add_argument("--pit-model", type=Path, default=None, help="Optional custom YOLO pit/pothole model (.pt)")
    parser.add_argument("--conf", type=float, default=0.28, help="Object detector confidence threshold")
    parser.add_argument("--face-conf", type=float, default=0.65, help="Face detector confidence threshold")
    parser.add_argument("--danger-dist", type=float, default=0.75, help="Near warning distance in meters")
    parser.add_argument("--caution-dist", type=float, default=1.40, help="Visual caution distance in meters")
    parser.add_argument("--width", type=int, default=640, help="Processing frame width in pixels")
    parser.add_argument("--no-voice", action="store_true", help="Disable spoken voice alerts")
    parser.add_argument("--no-gui", action="store_true", help="Run headless without OpenCV window")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = unlimited)")
    parser.add_argument("--save-out", type=Path, default=None, help="Save annotated video to MP4 path")
    return parser.parse_args()


def _process_single_image(
    img_path: Path,
    pipeline: ProximityVisionPipeline,
    alerts: AlertManager,
    cfg: DetectorConfig,
    show_gui: bool,
    save_out: Path | None,
) -> int:
    frame = cv2.imread(str(img_path))
    if frame is None:
        print(f"Error: Could not read image '{img_path}'.")
        return 1

    frame = resize_preserve_aspect(frame, cfg.process_width)
    analysis = pipeline.analyze(frame, is_single_image=True)

    submitted_danger = False
    if analysis.primary_threat is not None:
        pt = analysis.primary_threat
        evt = format_proximity_alert(pt.kind, pt.label, pt.zone, pt.direction, pt.distance_m)
        if evt is not None:
            alerts.submit(evt)
            print(f"[{pt.zone}] {evt.message}")
            submitted_danger = True

    if not submitted_danger and analysis.held_object is not None:
        held = analysis.held_object
        held_evt = format_held_object_alert(held.label, held.color)
        if held_evt is not None:
            alerts.submit(held_evt)
            print(f"[HELD] {held_evt.message}")
    elif not submitted_danger:
        print("[SAFE] No immediate hazards detected.")

    hud_frame = render_hud(frame, analysis, cfg, fps=0.0, last_spoken=alerts.last_message)
    if save_out is not None:
        cv2.imwrite(str(save_out), hud_frame)
        print(f"Saved annotated image to {save_out}")

    if show_gui:
        cv2.imshow("Proximity Vision - Object, Face, Pit & Wall Alerts", hud_frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        # Allow any submitted TTS utterance time to start before process exit
        time.sleep(1.8 if alerts.last_message else 0.1)
    return 0


def run_app(args: argparse.Namespace) -> int:
    cfg = DetectorConfig(
        yolo_model_path=args.yolo_model,
        yunet_model_path=args.face_model,
        pit_model_path=args.pit_model,
        object_conf=args.conf,
        face_conf=args.face_conf,
        danger_dist_m=args.danger_dist,
        caution_dist_m=args.caution_dist,
        process_width=args.width,
        enable_voice=not args.no_voice,
    )

    pipeline = ProximityVisionPipeline(cfg)
    alerts = AlertManager(
        enabled=cfg.enable_voice,
        voice_rate=cfg.voice_rate,
        critical_cooldown_s=cfg.critical_cooldown_s,
        warning_cooldown_s=cfg.object_announce_cooldown_s,
        info_cooldown_s=cfg.info_cooldown_s,
    )

    try:
        image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        source_path = Path(str(args.source))
        if not args.demo and source_path.suffix.lower() in image_exts and source_path.exists():
            return _process_single_image(
                source_path,
                pipeline,
                alerts,
                cfg,
                show_gui=not args.no_gui,
                save_out=args.save_out,
            )

        cap: cv2.VideoCapture | None = None
        demo_iter: Iterator[np.ndarray] | None = None

        if args.demo:
            demo_iter = generate_demo_frames()
        else:
            src: int | str = int(args.source) if str(args.source).isdigit() else str(args.source)
            cap = cv2.VideoCapture(src)
            if not cap.isOpened():
                print(f"Error: Unable to open video source '{args.source}'.")
                return 1

        writer: cv2.VideoWriter | None = None
        frame_count = 0
        prev_t = time.perf_counter()
        fps = 0.0

        window_name = "Proximity Vision - Object, Face, Pit & Wall Alerts"
        print("Started Proximity Vision. Keys: [Q]uit [V]oice [O]bjects [F]aces [P]it/Wall [+/-]Sensitivity [S]napshot")

        while True:
            if demo_iter is not None:
                try:
                    frame = next(demo_iter)
                except StopIteration:
                    break
            else:
                assert cap is not None
                ok, frame = cap.read()
                if not ok or frame is None:
                    break

            frame = resize_preserve_aspect(frame, cfg.process_width)
            analysis = pipeline.analyze(frame, is_single_image=False)

            alerts.enabled = cfg.enable_voice

            danger_evt = None
            if analysis.primary_threat is not None:
                pt = analysis.primary_threat
                danger_evt = format_proximity_alert(
                    pt.kind, pt.label, pt.zone, pt.direction, pt.distance_m
                )

            if danger_evt is not None:
                alerts.submit(danger_evt)
            elif analysis.held_object is not None:
                held = analysis.held_object
                held_evt = format_held_object_alert(held.label, held.color)
                if held_evt is not None:
                    alerts.submit(held_evt)

            now = time.perf_counter()
            dt = max(1e-4, now - prev_t)
            prev_t = now
            fps = 0.85 * fps + 0.15 * (1.0 / dt) if fps > 0 else (1.0 / dt)

            hud_frame = render_hud(frame, analysis, cfg, fps=fps, last_spoken=alerts.last_message)

            if args.save_out is not None:
                if writer is None:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(
                        str(args.save_out),
                        fourcc,
                        20.0,
                        (hud_frame.shape[1], hud_frame.shape[0]),
                    )
                writer.write(hud_frame)

            if not args.no_gui:
                cv2.imshow(window_name, hud_frame)
                key = cv2.waitKey(30 if demo_iter is not None else 1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("v"):
                    cfg.enable_voice = not cfg.enable_voice
                elif key == ord("o"):
                    cfg.enable_objects = not cfg.enable_objects
                elif key == ord("f"):
                    cfg.enable_faces = not cfg.enable_faces
                elif key == ord("p"):
                    cfg.enable_pit_wall = not cfg.enable_pit_wall
                elif key in (ord("+"), ord("=")):
                    cfg.pit_sensitivity = min(2.0, cfg.pit_sensitivity + 0.15)
                elif key in (ord("-"), ord("_")):
                    cfg.pit_sensitivity = max(0.4, cfg.pit_sensitivity - 0.15)
                elif key == ord("s"):
                    snap_path = Path(f"snapshot_{int(time.time())}.png")
                    cv2.imwrite(str(snap_path), hud_frame)
                    print(f"Saved snapshot: {snap_path}")

            frame_count += 1
            if args.max_frames > 0 and frame_count >= args.max_frames:
                break

        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        if not args.no_gui:
            cv2.destroyAllWindows()
    finally:
        alerts.close()

    return 0


def main() -> int:
    return run_app(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
