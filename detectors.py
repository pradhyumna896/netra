"""Object, face, pit/drop-off, and close-wall proximity detectors."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from audio_alerts import ZONE_CAUTION, ZONE_DANGER, ZONE_SAFE
from config import (
    ELONGATED_OBJECT_LENGTHS_M,
    FACE_WIDTH_M,
    HANDHELD_LABELS,
    INTER_OCULAR_M,
    KNOWN_OBJECT_WIDTHS_M,
    TOUCHABLE_LABELS,
    DetectorConfig,
)


@dataclass
class DetectionItem:
    """Unified detection result across objects, faces, pits, and walls."""

    kind: str  # "object" | "face" | "pit" | "wall"
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    distance_m: float | None
    proximity_score: float  # 0.0 (safe/far) .. 1.0 (very close)
    zone: str  # SAFE | CAUTION | DANGER
    direction: str  # left | ahead | right
    landmarks: list[tuple[int, int]] = field(default_factory=list)
    contour: np.ndarray | None = None
    color: str = ""
    is_held: bool = False
    is_reference_person: bool = False
    cam_distance_m: float | None = None


@dataclass
class FrameAnalysis:
    """Complete detection + threat summary for one video frame."""

    objects: list[DetectionItem]
    faces: list[DetectionItem]
    hazards: list[DetectionItem]
    primary_threat: DetectionItem | None
    overall_zone: str
    overall_proximity: float
    held_object: DetectionItem | None = None
    reference_person: DetectionItem | None = None
    distance_mode: str = "camera"


def estimate_direction(cx: float, frame_w: int) -> str:
    """Classify horizontal position relative to center path."""
    if frame_w <= 0:
        return "ahead"
    ratio = cx / float(frame_w)
    if ratio < 0.36:
        return "left"
    if ratio > 0.64:
        return "right"
    return "ahead"


def classify_zone(distance_m: float | None, cfg: DetectorConfig) -> str:
    """Map distance in meters to car-sensor style proximity zone."""
    if distance_m is None:
        return ZONE_SAFE
    if distance_m <= cfg.danger_dist_m:
        return ZONE_DANGER
    if distance_m <= cfg.caution_dist_m:
        return ZONE_CAUTION
    return ZONE_SAFE


def distance_to_proximity_score(distance_m: float | None, cfg: DetectorConfig) -> float:
    """Normalize distance into [0.0, 1.0] where 1.0 is closest."""
    if distance_m is None:
        return 0.0
    min_d = 0.25
    max_d = max(cfg.safe_dist_m, min_d + 0.5)
    norm = (max_d - distance_m) / (max_d - min_d)
    return max(0.0, min(1.0, norm))


def estimate_object_distance_m(
    label: str,
    bbox: tuple[int, int, int, int],
    frame_shape: tuple[int, ...],
    cfg: DetectorConfig,
) -> float:
    """Estimate object distance in meters using pinhole width + frame coverage fallback."""
    frame_h, frame_w = frame_shape[:2]
    x1, y1, x2, y2 = bbox
    box_w = max(1.0, float(x2 - x1))
    box_h = max(1.0, float(y2 - y1))

    focal_px = cfg.focal_length_px_640 * (frame_w / 640.0)
    width_ratio = box_w / max(frame_w, 1)
    height_ratio = box_h / max(frame_h, 1)
    area_ratio = (box_w * box_h) / max(float(frame_w * frame_h), 1.0)

    # Elongated handheld items (pencil, pen, bottle, etc.) use major-axis length
    elongated_len = ELONGATED_OBJECT_LENGTHS_M.get(label)
    if elongated_len is not None:
        major_px = max(box_w, box_h, 8.0)
        est = (elongated_len * focal_px) / major_px
        return float(max(0.25, min(12.0, est)))

    # Coverage fallback: large objects filling most of the frame width/area are very close
    dominant_ratio = max(width_ratio, height_ratio)
    coverage_d = 0.52 / max(dominant_ratio, 0.05)

    real_w = KNOWN_OBJECT_WIDTHS_M.get(label)
    if real_w is not None:
        pinhole_d = (real_w * focal_px) / max(box_w, 8.0)
        if area_ratio >= 0.65 or width_ratio >= 0.80:
            est = min(pinhole_d, 0.44 / max(width_ratio, 0.05))
        elif area_ratio > 0.25 or y2 >= 0.92 * frame_h:
            est = min(pinhole_d, coverage_d * 1.25)
        else:
            est = pinhole_d
    else:
        est = coverage_d

    return float(max(0.25, min(12.0, est)))


def estimate_face_distance_m(
    bbox: tuple[int, int, int, int],
    landmarks: list[tuple[int, int]],
    frame_w: int,
    cfg: DetectorConfig,
) -> float:
    """Estimate face distance using inter-ocular landmarks and face box width."""
    x1, _, x2, _ = bbox
    box_w = max(8.0, float(x2 - x1))
    focal_px = cfg.focal_length_px_640 * (max(frame_w, 1) / 640.0)
    d_box = (FACE_WIDTH_M * focal_px) / box_w

    if len(landmarks) >= 2:
        rx, ry = landmarks[0]
        lx, ly = landmarks[1]
        eye_px = math.hypot(lx - rx, ly - ry)
        if eye_px >= 6.0:
            d_eye = (INTER_OCULAR_M * focal_px) / eye_px
            est = 0.6 * d_eye + 0.4 * d_box
            return float(max(0.20, min(8.0, est)))

    return float(max(0.20, min(8.0, d_box)))


def classify_bgr_pixels_color(bgr_pixels: np.ndarray) -> str:
    """Classify an (N, 3) array of BGR pixels into the dominant natural colour name."""
    if bgr_pixels.size == 0:
        return ""
    hsv = cv2.cvtColor(bgr_pixels.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    h = hsv[:, 0].astype(np.int32)
    s = hsv[:, 1].astype(np.int32)
    v = hsv[:, 2].astype(np.int32)

    neutral = (s < 38) | ((s < 55) & (v < 70))
    counts: dict[str, int] = {}

    def _add(name: str, mask: np.ndarray) -> None:
        c = int(np.count_nonzero(mask))
        if c > 0:
            counts[name] = counts.get(name, 0) + c

    _add("black", neutral & (v < 55))
    _add("grey", neutral & (v >= 55) & (v < 180))
    _add("white", neutral & (v >= 180))

    chrom = ~neutral
    red_hue = chrom & ((h < 8) | (h >= 170))
    orange_hue = chrom & (h >= 8) & (h < 21)
    yellow_hue = chrom & (h >= 21) & (h < 35)
    green_hue = chrom & (h >= 35) & (h < 82)
    blue_hue = chrom & (h >= 82) & (h < 130)
    purple_hue = chrom & (h >= 130) & (h < 152)
    pink_hue = chrom & (h >= 152) & (h < 170)

    _add("brown", (red_hue & (v < 95)) | (orange_hue & (v < 135)) | (yellow_hue & (v < 115)))
    _add("pink", pink_hue | (red_hue & (v >= 165) & (s < 115)))
    _add("red", red_hue & (v >= 95) & ~((v >= 165) & (s < 115)))
    _add("orange", orange_hue & (v >= 135))
    _add("yellow", yellow_hue & (v >= 115))
    _add("green", green_hue)
    _add("blue", blue_hue)
    _add("purple", purple_hue)

    if not counts:
        return "grey"
    return max(counts.items(), key=lambda kv: kv[1])[0]


def detect_object_color(frame: np.ndarray, bbox: tuple[int, int, int, int]) -> str:
    """Estimate the foreground object colour while ignoring surrounding background."""
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_img, x2), min(h_img, y2)
    bw, bh = x2 - x1, y2 - y1
    if bw < 4 or bh < 4:
        return ""

    crop = frame[y1:y2, x1:x2]
    if bw > 64 or bh > 64:
        crop = cv2.resize(crop, (min(64, bw), min(64, bh)), interpolation=cv2.INTER_AREA)

    ch, cw = crop.shape[:2]
    # Sample surrounding border ring outside bbox to separate foreground from wall/desk
    pad = max(6, int(0.15 * max(bw, bh)))
    ox1, oy1 = max(0, x1 - pad), max(0, y1 - pad)
    ox2, oy2 = min(w_img, x2 + pad), min(h_img, y2 + pad)
    outer = frame[oy1:oy2, ox1:ox2]
    ring_mask = np.ones(outer.shape[:2], dtype=bool)
    ring_mask[y1 - oy1 : y2 - oy1, x1 - ox1 : x2 - ox1] = False
    ring_pixels = outer[ring_mask]

    # Central 60% core pixels inside object box
    cy1, cy2 = max(0, int(ch * 0.20)), max(1, int(ch * 0.80))
    cx1, cx2 = max(0, int(cw * 0.20)), max(1, int(cw * 0.80))
    core = crop[cy1:cy2, cx1:cx2].reshape(-1, 3)

    if ring_pixels.shape[0] >= 25:
        bg_bgr = np.median(ring_pixels.astype(np.float32), axis=0)
        flat_crop = crop.reshape(-1, 3).astype(np.float32)
        dist = np.linalg.norm(flat_crop - bg_bgr, axis=1)
        fg_mask = dist > 26.0
        if int(np.count_nonzero(fg_mask)) >= max(12, int(0.08 * flat_crop.shape[0])):
            return classify_bgr_pixels_color(crop.reshape(-1, 3)[fg_mask])

    return classify_bgr_pixels_color(core if core.size > 0 else crop.reshape(-1, 3))


def detect_hand_skin_ratio(frame: np.ndarray, bbox: tuple[int, int, int, int]) -> float:
    """Detect skin-tone pixels touching/around an object box (hand holding/touching)."""
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    pad = max(10, int(0.18 * max(x2 - x1, y2 - y1)))
    rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
    rx2, ry2 = min(w_img, x2 + pad), min(h_img, y2 + pad)
    roi = frame[ry1:ry2, rx1:rx2]
    if roi.size == 0:
        return 0.0
    ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    skin = (
        (ycrcb[:, :, 0] > 60)
        & (ycrcb[:, :, 1] >= 133)
        & (ycrcb[:, :, 1] <= 173)
        & (ycrcb[:, :, 2] >= 77)
        & (ycrcb[:, :, 2] <= 127)
    )
    return float(np.count_nonzero(skin)) / float(skin.size)


def _boxes_overlap_with_margin(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
    margin_ratio: float = 0.12,
) -> bool:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    mx = int(max(12, (ax2 - ax1) * margin_ratio))
    my = int(max(12, (ay2 - ay1) * margin_ratio))
    return not (ax2 + mx < bx1 or bx2 < ax1 - mx or ay2 + my < by1 or by2 < ay1 - my)


def is_object_held_or_touched(
    item: DetectionItem,
    person_boxes: list[tuple[int, int, int, int]],
    frame: np.ndarray,
) -> bool:
    """Return True when the user appears to be holding or touching the detected object."""
    if item.label in ("person", "face"):
        return False

    h, w = frame.shape[:2]
    x1, y1, x2, y2 = item.bbox
    cx = 0.5 * (x1 + x2) / max(w, 1)
    cy = 0.5 * (y1 + y2) / max(h, 1)
    in_center_zone = (0.15 <= cx <= 0.85) and (0.15 <= cy <= 0.90)

    overlaps_person = any(_boxes_overlap_with_margin(item.bbox, pb, 0.14) for pb in person_boxes)
    skin_ratio = detect_hand_skin_ratio(frame, item.bbox)
    hand_touching = skin_ratio >= 0.08
    dist_m = item.distance_m if item.distance_m is not None else 9.9

    if item.label in TOUCHABLE_LABELS:
        return (overlaps_person and dist_m <= 1.20) or hand_touching or (dist_m <= 0.58 and in_center_zone)

    if item.label in HANDHELD_LABELS:
        return overlaps_person or hand_touching or (dist_m <= 0.90 and in_center_zone)

    # Structural/large obstacles (table, door, couch, car, etc.) always act as collision warnings
    return False


def select_held_object(objects: list[DetectionItem]) -> DetectionItem | None:
    """Pick the most prominent held/touched object to announce."""
    held = [obj for obj in objects if obj.is_held]
    if not held:
        return None
    return max(
        held,
        key=lambda obj: (
            1 if obj.label in HANDHELD_LABELS else 0,
            obj.proximity_score,
            obj.confidence,
        ),
    )


class ObjectDetector:
    """YOLO-based general object detector with proximity calculation."""

    def __init__(self, model_path: Path, conf: float = 0.40) -> None:
        self.conf = conf
        self.model = YOLO(str(model_path))

    def detect(self, frame: np.ndarray, cfg: DetectorConfig) -> list[DetectionItem]:
        results = self.model.predict(frame, conf=self.conf, verbose=False)
        if not results:
            return []

        h, w = frame.shape[:2]
        items: list[DetectionItem] = []
        res = results[0]
        if res.boxes is None:
            return items

        names = res.names or {}
        for box in res.boxes:
            xyxy = box.xyxy[0].tolist()
            x1, y1, x2, y2 = (
                max(0, int(xyxy[0])),
                max(0, int(xyxy[1])),
                min(w - 1, int(xyxy[2])),
                min(h - 1, int(xyxy[3])),
            )
            if x2 <= x1 or y2 <= y1:
                continue

            cls_id = int(box.cls[0].item())
            raw_label = str(names.get(cls_id, f"class_{cls_id}"))
            label = "computer" if raw_label == "laptop" else ("table" if raw_label == "dining table" else raw_label)
            conf = float(box.conf[0].item())
            dist_m = estimate_object_distance_m(label, (x1, y1, x2, y2), frame.shape, cfg)
            zone = classify_zone(dist_m, cfg)
            score = distance_to_proximity_score(dist_m, cfg)
            cx = 0.5 * (x1 + x2)
            color = (
                detect_object_color(frame, (x1, y1, x2, y2))
                if (cfg.enable_color_and_hold and label != "person")
                else ""
            )
            items.append(
                DetectionItem(
                    kind="object",
                    label=label,
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                    distance_m=dist_m,
                    proximity_score=score,
                    zone=zone,
                    direction=estimate_direction(cx, w),
                    color=color,
                )
            )

        if cfg.enable_color_and_hold and items:
            person_boxes = [it.bbox for it in items if it.label == "person"]
            for it in items:
                it.is_held = is_object_held_or_touched(it, person_boxes, frame)

        return items


class FaceDetector:
    """OpenCV YuNet DNN face detector with landmark-assisted distance estimation."""

    def __init__(self, model_path: Path, score_threshold: float = 0.65) -> None:
        self._input_size: tuple[int, int] = (320, 320)
        self._detector = cv2.FaceDetectorYN.create(
            str(model_path),
            "",
            self._input_size,
            score_threshold=score_threshold,
            nms_threshold=0.3,
            top_k=500,
        )

    def detect(self, frame: np.ndarray, cfg: DetectorConfig) -> list[DetectionItem]:
        h, w = frame.shape[:2]
        if (w, h) != self._input_size:
            self._detector.setInputSize((w, h))
            self._input_size = (w, h)

        _, raw_faces = self._detector.detect(frame)
        if raw_faces is None or len(raw_faces) == 0:
            return []

        items: list[DetectionItem] = []
        for row in raw_faces:
            x, y, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            x1 = max(0, int(round(x)))
            y1 = max(0, int(round(y)))
            x2 = min(w - 1, int(round(x + bw)))
            y2 = min(h - 1, int(round(y + bh)))
            if x2 <= x1 or y2 <= y1:
                continue

            landmarks = [
                (int(round(row[4])), int(round(row[5]))),  # right eye
                (int(round(row[6])), int(round(row[7]))),  # left eye
                (int(round(row[8])), int(round(row[9]))),  # nose tip
                (int(round(row[10])), int(round(row[11]))),  # right mouth
                (int(round(row[12])), int(round(row[13]))),  # left mouth
            ]
            conf = float(row[14])
            dist_m = estimate_face_distance_m((x1, y1, x2, y2), landmarks, w, cfg)
            zone = classify_zone(dist_m, cfg)
            score = distance_to_proximity_score(dist_m, cfg)
            cx = 0.5 * (x1 + x2)
            items.append(
                DetectionItem(
                    kind="face",
                    label="face",
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                    distance_m=dist_m,
                    proximity_score=score,
                    zone=zone,
                    direction=estimate_direction(cx, w),
                    landmarks=landmarks,
                )
            )
        return items


class PitAndWallDetector:
    """Detects ground pits/drop-offs and very close walls/flat obstructions."""

    def __init__(self, pit_model_path: Path | None = None) -> None:
        self._custom_pit_yolo: YOLO | None = None
        if pit_model_path is not None and pit_model_path.exists():
            self._custom_pit_yolo = YOLO(str(pit_model_path))
        self._wall_streak = 0

    def detect(
        self,
        frame: np.ndarray,
        cfg: DetectorConfig,
        existing_objects: list[DetectionItem],
        is_single_image: bool = False,
        existing_faces: list[DetectionItem] | None = None,
    ) -> list[DetectionItem]:
        hazards: list[DetectionItem] = []

        if self._custom_pit_yolo is not None:
            hazards.extend(self._detect_custom_pit_yolo(frame, cfg))

        hazards.extend(self._detect_ground_pits(frame, cfg, existing_objects))
        if not hazards:
            wall = self._detect_close_wall(
                frame,
                cfg,
                existing_objects,
                existing_faces or [],
                is_single_image,
            )
            if wall is not None:
                hazards.append(wall)
        else:
            self._wall_streak = 0
        return hazards

    def _detect_custom_pit_yolo(
        self, frame: np.ndarray, cfg: DetectorConfig
    ) -> list[DetectionItem]:
        assert self._custom_pit_yolo is not None
        results = self._custom_pit_yolo.predict(frame, conf=cfg.object_conf, verbose=False)
        if not results or results[0].boxes is None:
            return []

        h, w = frame.shape[:2]
        items: list[DetectionItem] = []
        for box in results[0].boxes:
            xyxy = box.xyxy[0].tolist()
            x1, y1, x2, y2 = (
                max(0, int(xyxy[0])),
                max(0, int(xyxy[1])),
                min(w - 1, int(xyxy[2])),
                min(h - 1, int(xyxy[3])),
            )
            if x2 <= x1 or y2 <= y1:
                continue
            cy = 0.5 * (y1 + y2)
            progress = max(0.0, min(1.0, (cy - h * 0.45) / max(h * 0.55, 1.0)))
            dist_m = max(0.30, 2.2 - 1.85 * progress)
            items.append(
                DetectionItem(
                    kind="pit",
                    label="pit",
                    confidence=float(box.conf[0].item()),
                    bbox=(x1, y1, x2, y2),
                    distance_m=dist_m,
                    proximity_score=distance_to_proximity_score(dist_m, cfg),
                    zone=classify_zone(dist_m, cfg),
                    direction=estimate_direction(0.5 * (x1 + x2), w),
                )
            )
        return items

    def _detect_ground_pits(
        self,
        frame: np.ndarray,
        cfg: DetectorConfig,
        existing_objects: list[DetectionItem],
    ) -> list[DetectionItem]:
        h, w = frame.shape[:2]
        roi_top = int(h * cfg.pit_roi_top_ratio)
        if h - roi_top < 32:
            return []

        roi = frame[roi_top:h, :]
        roi_h, roi_w = roi.shape[:2]
        roi_area = float(roi_h * roi_w)

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Exclude regions already explained by detected YOLO objects so dark shoes/tires don't trigger
        object_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
        for obj in existing_objects:
            ox1, oy1, ox2, oy2 = obj.bbox
            ry1 = max(0, oy1 - roi_top)
            ry2 = min(roi_h, oy2 - roi_top)
            if ry2 > ry1 and ox2 > ox1:
                object_mask[ry1:ry2, max(0, ox1) : min(roi_w, ox2)] = 255

        valid_pixels = blurred[object_mask == 0]
        if valid_pixels.size < 200:
            return []

        floor_med = float(np.median(valid_pixels))
        if floor_med < 20.0:
            # Frame floor is pitch black; let close-wall/occlusion detector handle it
            return []

        sens = max(0.4, min(2.0, cfg.pit_sensitivity))
        dark_cutoff = min(
            floor_med * cfg.pit_darkness_ratio * sens,
            floor_med - (cfg.pit_min_contrast_diff / sens),
        )
        dark_cutoff = max(12.0, dark_cutoff)

        _, global_dark = cv2.threshold(blurred, dark_cutoff, 255, cv2.THRESH_BINARY_INV)
        block_size = max(31, (min(roi_w, roi_h) // 6) | 1)
        adaptive_dark = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block_size,
            max(8, int(14 / sens)),
        )

        combined = cv2.bitwise_and(global_dark, adaptive_dark)
        combined[object_mask > 0] = 0

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cleaned = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel, iterations=1)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return []

        edges = cv2.Canny(blurred, 45, 135)
        min_area = cfg.pit_min_area_ratio * roi_area / sens
        max_area = cfg.pit_max_area_ratio * roi_area

        pits: list[DetectionItem] = []
        ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue

            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < 22 or bh < 14:
                continue

            inner_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
            cv2.drawContours(inner_mask, [cnt], -1, 255, thickness=-1)
            dilated = cv2.dilate(inner_mask, ring_kernel, iterations=1)
            ring_mask = cv2.bitwise_and(cv2.subtract(dilated, inner_mask), cv2.bitwise_not(object_mask))

            inner_vals = blurred[inner_mask > 0]
            ring_vals = blurred[ring_mask > 0]
            if inner_vals.size == 0 or ring_vals.size < 40:
                continue

            inner_mean = float(np.mean(inner_vals))
            ring_mean = float(np.mean(ring_vals))
            contrast = ring_mean - inner_mean
            if contrast < (cfg.pit_min_contrast_diff / sens):
                continue
            if inner_mean > ring_mean * (0.72 * min(1.15, sens)):
                continue

            # Rim edge support check
            rim_band = cv2.subtract(cv2.dilate(inner_mask, np.ones((5, 5), np.uint8)), inner_mask)
            rim_edge_ratio = float(np.count_nonzero(edges[rim_band > 0])) / max(
                1, int(np.count_nonzero(rim_band))
            )
            if rim_edge_ratio < 0.04:
                continue

            full_y1 = roi_top + by
            full_y2 = roi_top + by + bh
            full_x1 = bx
            full_x2 = bx + bw

            # Closer pits sit lower in the ROI (near front bumper/feet) and span wider horizontally
            cy_roi = by + 0.70 * bh
            bottom_progress = max(0.0, min(1.0, (by + bh) / max(roi_h, 1)))
            ground_progress = max(0.0, min(1.0, cy_roi / max(roi_h, 1)))
            width_factor = min(1.0, bw / max(roi_w * 0.55, 1.0))
            effective_progress = min(
                1.0,
                max(
                    0.70 * ground_progress + 0.30 * width_factor,
                    0.92 * bottom_progress,
                ),
            )
            dist_m = max(0.30, 2.15 - 1.85 * effective_progress)

            conf = min(0.98, 0.45 + (contrast / 120.0) * 0.4 + min(0.15, rim_edge_ratio))
            full_contour = cnt.copy()
            full_contour[:, 0, 1] += roi_top

            pits.append(
                DetectionItem(
                    kind="pit",
                    label="pit",
                    confidence=float(conf),
                    bbox=(full_x1, full_y1, full_x2, full_y2),
                    distance_m=float(dist_m),
                    proximity_score=distance_to_proximity_score(dist_m, cfg),
                    zone=classify_zone(dist_m, cfg),
                    direction=estimate_direction(0.5 * (full_x1 + full_x2), w),
                    contour=full_contour,
                )
            )

        return pits

    def _detect_close_wall(
        self,
        frame: np.ndarray,
        cfg: DetectorConfig,
        existing_objects: list[DetectionItem],
        existing_faces: list[DetectionItem],
        is_single_image: bool,
    ) -> DetectionItem | None:
        h, w = frame.shape[:2]
        # Never fire close-wall if objects or faces are visible in the scene
        if existing_objects or existing_faces:
            self._wall_streak = max(0, self._wall_streak - 2)
            return None

        cx1, cx2 = int(w * 0.08), int(w * 0.92)
        cy1, cy2 = int(h * 0.08), int(h * 0.92)
        region = frame[cy1:cy2, cx1:cx2]
        if region.size == 0:
            return None

        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 35, 110)
        edge_density = float(np.count_nonzero(edges)) / float(edges.size)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        std_luma = float(np.std(gray))
        mean_luma = float(np.mean(gray))

        # Only trigger when the camera is very near (~0.3m - 0.5m) to a flat wall or blocked
        low_texture_wall = (
            edge_density <= cfg.wall_center_edge_max
            and lap_var <= cfg.wall_laplacian_var_max
            and std_luma <= cfg.wall_std_luma_max
        )
        blocked_lens = mean_luma < 12.0 and std_luma < 8.0

        if low_texture_wall or blocked_lens:
            self._wall_streak += 1
        else:
            self._wall_streak = max(0, self._wall_streak - 2)

        needed = 1 if is_single_image else cfg.wall_confirm_frames
        if self._wall_streak < needed:
            return None

        flatness = max(0.0, min(1.0, 1.0 - (edge_density / max(cfg.wall_center_edge_max, 1e-4))))
        dist_m = max(0.30, 0.75 - 0.45 * flatness)
        if dist_m > cfg.wall_danger_dist_m:
            return None
        conf = min(0.99, 0.72 + 0.25 * flatness)

        return DetectionItem(
            kind="wall",
            label="wall" if not blocked_lens else "wall / obstruction",
            confidence=float(conf),
            bbox=(cx1, cy1, cx2, cy2),
            distance_m=float(dist_m),
            proximity_score=distance_to_proximity_score(dist_m, cfg),
            zone=ZONE_DANGER,
            direction="ahead",
        )


def bbox_center_xz_m(
    bbox: tuple[int, int, int, int],
    cam_z_m: float,
    frame_w: int,
    cfg: DetectorConfig,
) -> tuple[float, float]:
    """Project detection center to horizontal ground-plane (X, Z) meters from camera."""
    x1, _, x2, _ = bbox
    cx = 0.5 * (x1 + x2)
    focal_px = cfg.focal_length_px_640 * (max(frame_w, 1) / 640.0)
    x_m = ((cx - 0.5 * frame_w) / max(focal_px, 1.0)) * cam_z_m
    return float(x_m), float(cam_z_m)


def compute_person_to_target_distance(
    person: DetectionItem,
    target: DetectionItem,
    frame_w: int,
    cfg: DetectorConfig,
) -> tuple[float, str]:
    """Compute horizontal ground-plane distance (m) and relative direction from person to target."""
    pz = person.cam_distance_m if person.cam_distance_m is not None else (person.distance_m or 1.0)
    tz = target.cam_distance_m if target.cam_distance_m is not None else (target.distance_m or 1.0)
    px, pz = bbox_center_xz_m(person.bbox, pz, frame_w, cfg)
    tx, tz = bbox_center_xz_m(target.bbox, tz, frame_w, cfg)

    dx = tx - px
    dz = tz - pz
    raw_xz = math.hypot(dx, dz)

    person_half = 0.22
    target_half = min(0.45, 0.5 * KNOWN_OBJECT_WIDTHS_M.get(target.label, 0.25))
    dist_m = max(0.15, raw_xz - 0.5 * (person_half + target_half))

    if dx < -0.25:
        direction = "left"
    elif dx > 0.25:
        direction = "right"
    else:
        direction = "ahead"
    return float(dist_m), direction


def _point_in_box(px: float, py: float, box: tuple[int, int, int, int], margin: float = 0.08) -> bool:
    x1, y1, x2, y2 = box
    mx = (x2 - x1) * margin
    my = (y2 - y1) * margin
    return (x1 - mx <= px <= x2 + mx) and (y1 - my <= py <= y2 + my)


def apply_person_relative_distances(
    objects: list[DetectionItem],
    faces: list[DetectionItem],
    hazards: list[DetectionItem],
    frame_shape: tuple[int, ...],
    cfg: DetectorConfig,
) -> tuple[DetectionItem | None, str]:
    """Select reference person and recompute distances from person to every other target."""
    frame_w = frame_shape[1]

    # Store original camera depths before converting distance_m to person-relative distance
    for it in objects + faces + hazards:
        if it.cam_distance_m is None:
            it.cam_distance_m = it.distance_m

    persons = [o for o in objects if o.label == "person"]
    ref_person: DetectionItem | None = None
    if persons:
        ref_person = max(
            persons,
            key=lambda p: (
                (p.bbox[2] - p.bbox[0]) * (p.bbox[3] - p.bbox[1]),
                -(p.cam_distance_m or 99.0),
            ),
        )
    elif faces:
        ref_person = max(
            faces,
            key=lambda f: (
                (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                -(f.cam_distance_m or 99.0),
            ),
        )

    if ref_person is None:
        return None, "camera"

    # Link any face inside a person box to that person (refine depth + avoid self-alarm)
    for f in faces:
        fx = 0.5 * (f.bbox[0] + f.bbox[2])
        fy = 0.5 * (f.bbox[1] + f.bbox[3])
        if ref_person.kind == "object" and _point_in_box(fx, fy, ref_person.bbox):
            if f.cam_distance_m is not None:
                ref_person.cam_distance_m = f.cam_distance_m
            f.is_reference_person = True
            f.distance_m = 0.0
            f.proximity_score = 0.0
            f.zone = ZONE_SAFE

    ref_person.is_reference_person = True
    ref_person.distance_m = 0.0
    ref_person.proximity_score = 0.0
    ref_person.zone = ZONE_SAFE

    for it in objects + faces + hazards:
        if it is ref_person or it.is_reference_person or it.kind == "wall":
            continue
        dist_m, rel_dir = compute_person_to_target_distance(ref_person, it, frame_w, cfg)
        it.distance_m = dist_m
        it.direction = rel_dir
        it.zone = classify_zone(dist_m, cfg)
        it.proximity_score = distance_to_proximity_score(dist_m, cfg)

    return ref_person, "person"


def select_primary_threat(items: list[DetectionItem]) -> DetectionItem | None:
    """Pick the most urgent threat across non-reference, non-held objects, faces, pits, and walls."""
    candidates = [it for it in items if not it.is_reference_person and not it.is_held]
    if not candidates:
        return None

    zone_rank = {ZONE_DANGER: 3, ZONE_CAUTION: 2, ZONE_SAFE: 1}
    kind_bonus = {"pit": 0.25, "wall": 0.20, "face": 0.05, "object": 0.0}

    def sort_key(item: DetectionItem) -> tuple[int, float, float]:
        z = zone_rank.get(item.zone, 0)
        score = item.proximity_score + kind_bonus.get(item.kind, 0.0)
        inv_dist = -(item.distance_m if item.distance_m is not None else 99.0)
        return (z, score, inv_dist)

    return max(candidates, key=sort_key)


class ProximityVisionPipeline:
    """Orchestrates object, face, pit, and close-wall detection per frame."""

    def __init__(self, cfg: DetectorConfig) -> None:
        self.cfg = cfg
        self.object_detector = ObjectDetector(cfg.yolo_model_path, conf=cfg.object_conf)
        self.face_detector = FaceDetector(cfg.yunet_model_path, score_threshold=cfg.face_conf)
        self.pit_wall_detector = PitAndWallDetector(cfg.pit_model_path)

    def analyze(self, frame: np.ndarray, is_single_image: bool = False) -> FrameAnalysis:
        objects = (
            self.object_detector.detect(frame, self.cfg)
            if self.cfg.enable_objects
            else []
        )
        faces = (
            self.face_detector.detect(frame, self.cfg)
            if self.cfg.enable_faces
            else []
        )
        hazards = (
            self.pit_wall_detector.detect(
                frame,
                self.cfg,
                objects,
                is_single_image=is_single_image,
                existing_faces=faces,
            )
            if self.cfg.enable_pit_wall
            else []
        )

        ref_person, distance_mode = apply_person_relative_distances(
            objects, faces, hazards, frame.shape, self.cfg
        )
        all_items = objects + faces + hazards
        primary = select_primary_threat(all_items)
        held_object = select_held_object(objects) if self.cfg.enable_color_and_hold else None
        overall_zone = primary.zone if primary is not None else ZONE_SAFE
        overall_prox = max(
            (it.proximity_score for it in all_items if not it.is_reference_person),
            default=0.0,
        )

        return FrameAnalysis(
            objects=objects,
            faces=faces,
            hazards=hazards,
            primary_threat=primary,
            overall_zone=overall_zone,
            overall_proximity=overall_prox,
            held_object=held_object,
            reference_person=ref_person,
            distance_mode=distance_mode,
        )
