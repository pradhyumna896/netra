# Proximity Vision: Object, Colour, Face, Pit & Wall Voice Alert System

A real-time computer vision safety & assistive voice application built with **Ultralytics YOLOWorld (`yolo_world_custom.pt`) / YOLO11**, **OpenCV YuNet Face Detection**, **Object Colour & Hold/Touch Detection**, **Ground Pit & Close-Wall Detection**, and **Non-Blocking Voice Alerts** (no beep sounds).

## Features

- **34 Everyday Objects (`yolo_world_custom.pt`)**: Detects `pencil`, `pen`, `book`, `computer`, `chair`, `table`, `keyboard`, `mouse`, `cell phone`, `bottle`, `cup`, `glasses`, `backpack`, `scissors`, `headphones`, `person`, `car`, `door`, and more.
- **Colour Detection & Hold/Touch Speech**: Identifies the foreground colour (`grey`, `black`, `white`, `red`, `blue`, `green`, `yellow`, `orange`, `brown`, `pink`, `purple`) of every detected object and speaks when you hold or touch it—for example:
  - Holding a grey pencil → *"That's pencil, colour grey."*
  - Touching a chair → *"That's chair, colour black."*
- **Person-to-Object Distance (`Ref: PERSON` / `Ref: CAMERA`)**: When a person is visible in the frame, distances and proximity warnings are measured **from that person to each object, pit, or other person** (not from the person to the camera). When no person is in view (first-person/dashcam POV), distances are measured from the camera.
- **Face Detection (`YuNet ONNX`) & Very-Near Person Warning**: Detects faces with 5-point landmarks, links the reference user's own face to avoid self-warnings, and speaks `"Warning! Person very near ahead!"` when another person comes within `0.75m`.
- **Pit / Drop-Off Detection**: Analyzes the lower ground-plane ROI for enclosed dark pits/holes while masking out detected objects, speaking `"Warning! Pit very near ahead! Stop!"` when within `0.75m`.
- **Close-Wall & Obstacle Detection (`<= 0.75m`)**: Speaks `"Warning! Very close to wall! Stop!"` when near a wall (`0.3m - 0.75m`), and `"Warning! table very near ahead!"` (or other obstacles) when within `0.75m`.
- **Voice-Only Alerts (No Beeps)**: Uses a persistent background Windows SAPI speech thread with priority interruption and cooldowns.

## Project Structure

- `main.py` — CLI entry point supporting webcam, video files, single images, and `--demo` simulation mode.
- `detectors.py` — `ObjectDetector`, `FaceDetector`, `PitAndWallDetector`, colour & hold/touch detectors, and `ProximityVisionPipeline`.
- `audio_alerts.py` — `AlertManager` & `WindowsSpeechBackend` (Windows SAPI TTS).
- `hud.py` — Visual ADAS HUD overlay renderer showing object names, colours, holding state, and distances.
- `config.py` — Tunable thresholds, known object widths, handheld/touchable rules, and model paths.
- `models/` — `yolo_world_custom.pt`, `yolov8s-worldv2.pt`, `yolo11n.pt`, and `face_detection_yunet_2023mar.onnx`.
- `tests/test_pipeline.py` — Automated test suite.

## Usage

### 1. Live Webcam (Default)
```powershell
python main.py
```

### 2. Built-in Pit & Wall Alert Demo
```powershell
python main.py --demo
```

### 3. Video or Image File
```powershell
python main.py --source path\to\video.mp4
python main.py --source path\to\photo.jpg
```

### 4. Useful Options
```powershell
python main.py --yolo-model models\yolo11n.pt  # switch to fast COCO-only YOLO11n
python main.py --danger-dist 0.50 --caution-dist 1.20
python main.py --no-voice                      # visual HUD only
python main.py --pit-model my_pit.pt           # optional custom YOLO pit model
python main.py --save-out out.mp4
```

### Live Keyboard Shortcuts
- `Q` / `Esc`: Quit
- `V`: Toggle voice alerts
- `O`: Toggle object detection
- `F`: Toggle face detection
- `P`: Toggle pit & wall detection
- `+` / `-`: Adjust pit detector sensitivity
- `S`: Save HUD snapshot PNG

## Running Tests
```powershell
python -m unittest discover -s tests -v
```
