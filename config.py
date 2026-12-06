"""Configuration constants and runtime settings for proximity, object, colour, face, pit, and wall detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

CUSTOM_WORLD_MODEL = MODELS_DIR / "yolo_world_custom.pt"
FALLBACK_YOLO_MODEL = MODELS_DIR / "yolo11n.pt"
DEFAULT_YOLO_MODEL = CUSTOM_WORLD_MODEL if CUSTOM_WORLD_MODEL.exists() else FALLBACK_YOLO_MODEL
DEFAULT_YUNET_MODEL = MODELS_DIR / "face_detection_yunet_2023mar.onnx"

# Approximate real-world horizontal widths (meters) for common detected classes
# Used for monocular pinhole distance estimation: D = (W_real * focal_px) / w_px
KNOWN_OBJECT_WIDTHS_M: dict[str, float] = {
    "person": 0.50,
    "bicycle": 0.65,
    "car": 1.80,
    "motorcycle": 0.80,
    "bus": 2.50,
    "truck": 2.40,
    "chair": 0.55,
    "table": 1.10,
    "dining table": 1.20,
    "couch": 1.80,
    "bed": 1.50,
    "door": 0.90,
    "computer": 0.42,
    "laptop": 0.35,
    "tv": 1.00,
    "keyboard": 0.42,
    "mouse": 0.065,
    "cell phone": 0.075,
    "book": 0.17,
    "backpack": 0.35,
    "umbrella": 0.90,
    "bottle": 0.08,
    "cup": 0.09,
    "glasses": 0.14,
    "headphones": 0.18,
    "clock": 0.25,
    "bowl": 0.16,
    "apple": 0.08,
    "banana": 0.16,
    "shoe": 0.24,
    "box": 0.28,
    "pencil": 0.15,
    "pen": 0.14,
    "scissors": 0.16,
    "remote": 0.17,
    "spoon": 0.16,
    "fork": 0.16,
}

# Elongated handheld objects where major axis length is more reliable than box width
ELONGATED_OBJECT_LENGTHS_M: dict[str, float] = {
    "pencil": 0.16,
    "pen": 0.14,
    "bottle": 0.22,
    "remote": 0.17,
    "spoon": 0.17,
    "fork": 0.17,
    "scissors": 0.18,
    "umbrella": 0.75,
}

# Handheld vs touchable everyday objects for hold/touch colour speech
HANDHELD_LABELS: set[str] = {
    "pencil",
    "pen",
    "book",
    "cell phone",
    "bottle",
    "cup",
    "glasses",
    "scissors",
    "headphones",
    "remote",
    "spoon",
    "fork",
    "bowl",
    "apple",
    "banana",
    "mouse",
    "box",
    "shoe",
    "umbrella",
}

TOUCHABLE_LABELS: set[str] = {
    "chair",
    "computer",
    "keyboard",
    "backpack",
    "clock",
}

# Average adult face width & inter-ocular distance (meters)
FACE_WIDTH_M = 0.16
INTER_OCULAR_M = 0.063


@dataclass
class DetectorConfig:
    """Runtime settings for detection, colour analysis, proximity zones, and voice alerts."""

    yolo_model_path: Path = DEFAULT_YOLO_MODEL
    yunet_model_path: Path = DEFAULT_YUNET_MODEL
    pit_model_path: Path | None = None

    # Detection toggles
    enable_objects: bool = True
    enable_faces: bool = True
    enable_pit_wall: bool = True
    enable_color_and_hold: bool = True

    # Confidence thresholds
    object_conf: float = 0.28
    face_conf: float = 0.65

    # Monocular camera focal length equivalent at 640px frame width
    focal_length_px_640: float = 680.0

    # Proximity thresholds (meters): safety warnings trigger ONLY in DANGER (very near)
    danger_dist_m: float = 0.75
    caution_dist_m: float = 1.40
    safe_dist_m: float = 2.40
    wall_danger_dist_m: float = 0.75

    # Pit / ground hazard heuristic parameters (lower floor ROI)
    pit_roi_top_ratio: float = 0.52
    pit_min_area_ratio: float = 0.012
    pit_max_area_ratio: float = 0.35
    pit_darkness_ratio: float = 0.58
    pit_min_contrast_diff: float = 26.0
    pit_sensitivity: float = 1.0

    # Wall proximity parameters (triggers when ~0.3m - 0.75m from wall)
    wall_center_edge_max: float = 0.015
    wall_laplacian_var_max: float = 38.0
    wall_std_luma_max: float = 26.0
    wall_confirm_frames: int = 5

    # Voice alert settings (no beeps)
    enable_voice: bool = True
    voice_rate: int = 1  # -10 to 10 on Windows SAPI
    critical_cooldown_s: float = 4.5
    warning_cooldown_s: float = 6.0
    info_cooldown_s: float = 8.0
    object_announce_cooldown_s: float = 6.0

    # Target processing width (maintains aspect ratio for speed)
    process_width: int = 640

    # Extra classes considered high-priority obstacles if close
    priority_labels: set[str] = field(
        default_factory=lambda: {
            "person",
            "car",
            "truck",
            "bus",
            "motorcycle",
            "bicycle",
            "chair",
            "couch",
            "dining table",
            "table",
            "door",
        }
    )
