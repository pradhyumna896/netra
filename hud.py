"""Car-style ADAS proximity HUD overlay for objects, faces, pits, and walls."""

from __future__ import annotations

import cv2
import numpy as np

from audio_alerts import ZONE_CAUTION, ZONE_DANGER, ZONE_SAFE
from config import DetectorConfig
from detectors import DetectionItem, FrameAnalysis

ZONE_COLORS: dict[str, tuple[int, int, int]] = {
    ZONE_SAFE: (75, 205, 85),
    ZONE_CAUTION: (0, 200, 255),
    ZONE_DANGER: (45, 45, 255),
}


def _draw_label_pill(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    bg_color: tuple[int, int, int],
    fg_color: tuple[int, int, int] = (255, 255, 255),
    scale: float = 0.50,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    top = max(0, y - th - 8)
    left = max(0, x)
    right = min(img.shape[1] - 1, left + tw + 10)
    bottom = min(img.shape[0] - 1, top + th + 8)
    cv2.rectangle(img, (left, top), (right, bottom), bg_color, -1)
    cv2.putText(
        img,
        text,
        (left + 5, bottom - 4 - baseline // 2),
        font,
        scale,
        fg_color,
        thickness,
        cv2.LINE_AA,
    )


def _draw_parking_guides(
    canvas: np.ndarray,
    analysis: FrameAnalysis,
) -> None:
    """Draw car reverse-camera style proximity rails and segmented zone bars."""
    h, w = canvas.shape[:2]
    cx = w // 2
    bottom_y = h - 18

    # Three perspective bands: Red (closest), Amber (mid), Green (far)
    bands = [
        (ZONE_DANGER, 0.96, 0.86, 0.34, 0.27),
        (ZONE_CAUTION, 0.85, 0.74, 0.26, 0.20),
        (ZONE_SAFE, 0.73, 0.63, 0.19, 0.14),
    ]

    active_zone = analysis.overall_zone
    active_dir = analysis.primary_threat.direction if analysis.primary_threat else "ahead"

    for zone_name, y_bot_r, y_top_r, w_bot_r, w_top_r in bands:
        y_bot = int(h * y_bot_r)
        y_top = int(h * y_top_r)
        dx_bot = int(w * w_bot_r)
        dx_top = int(w * w_top_r)

        color = ZONE_COLORS[zone_name]
        is_lit = (
            (zone_name == ZONE_DANGER and active_zone == ZONE_DANGER)
            or (zone_name == ZONE_CAUTION and active_zone in (ZONE_CAUTION, ZONE_DANGER))
            or (zone_name == ZONE_SAFE and active_zone == ZONE_SAFE)
        )
        thickness = 4 if is_lit else 2
        draw_color = color if is_lit else tuple(int(c * 0.45) for c in color)

        # Left rail
        cv2.line(canvas, (cx - dx_bot, y_bot), (cx - dx_top, y_top), draw_color, thickness, cv2.LINE_AA)
        # Right rail
        cv2.line(canvas, (cx + dx_bot, y_bot), (cx + dx_top, y_top), draw_color, thickness, cv2.LINE_AA)

        # Cross arc bar at top of band; highlight sector matching threat direction
        if zone_name == active_zone and active_zone != ZONE_SAFE:
            seg_pts = [
                ("left", (cx - dx_top, y_top), (cx - dx_top // 3, y_top - 4)),
                ("ahead", (cx - dx_top // 3, y_top - 4), (cx + dx_top // 3, y_top - 4)),
                ("right", (cx + dx_top // 3, y_top - 4), (cx + dx_top, y_top)),
            ]
            for seg_dir, p1, p2 in seg_pts:
                seg_col = color if seg_dir == active_dir or active_dir == "ahead" else draw_color
                seg_th = 6 if seg_dir == active_dir else 2
                cv2.line(canvas, p1, p2, seg_col, seg_th, cv2.LINE_AA)
        else:
            cv2.line(canvas, (cx - dx_top, y_top), (cx + dx_top, y_top), draw_color, 1, cv2.LINE_AA)

    # Bottom proximity bar meter
    bar_w = min(260, w // 3)
    bar_x = cx - bar_w // 2
    cv2.rectangle(canvas, (bar_x, bottom_y - 8), (bar_x + bar_w, bottom_y), (40, 40, 40), -1)
    fill_w = int(bar_w * analysis.overall_proximity)
    if fill_w > 0:
        cv2.rectangle(
            canvas,
            (bar_x, bottom_y - 8),
            (bar_x + fill_w, bottom_y),
            ZONE_COLORS[active_zone],
            -1,
        )
    cv2.rectangle(canvas, (bar_x, bottom_y - 8), (bar_x + bar_w, bottom_y), (180, 180, 180), 1)


def _draw_detection(canvas: np.ndarray, item: DetectionItem) -> None:
    x1, y1, x2, y2 = item.bbox
    dist_txt = f" ~{item.distance_m:.1f}m" if item.distance_m is not None else ""

    if item.is_reference_person:
        ref_color = (220, 175, 45)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), ref_color, 2)
        if item.kind == "face":
            for lx, ly in item.landmarks:
                cv2.circle(canvas, (lx, ly), 2, (0, 255, 255), -1)
        _draw_label_pill(
            canvas,
            f"USER ({item.label.upper()})",
            x1,
            y1,
            ref_color,
            fg_color=(15, 15, 15),
        )
        return

    if item.kind == "face":
        color = ZONE_COLORS[ZONE_DANGER] if item.zone == ZONE_DANGER else (255, 220, 40)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        for lx, ly in item.landmarks:
            cv2.circle(canvas, (lx, ly), 2, (0, 255, 255), -1)
        _draw_label_pill(
            canvas,
            f"FACE ({int(item.confidence * 100)}%){dist_txt}",
            x1,
            y1,
            color,
            fg_color=(15, 15, 15) if item.zone != ZONE_DANGER else (255, 255, 255),
        )
        return

    if item.kind == "pit":
        overlay = canvas.copy()
        if item.contour is not None:
            cv2.drawContours(overlay, [item.contour], -1, (0, 90, 255), -1)
            cv2.addWeighted(overlay, 0.32, canvas, 0.68, 0, canvas)
            cv2.drawContours(canvas, [item.contour], -1, (0, 140, 255), 2)
        color = ZONE_COLORS[item.zone]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        _draw_label_pill(
            canvas,
            f"PIT / DROP-OFF{dist_txt} [{item.direction.upper()}]",
            x1,
            y1,
            (0, 80, 235),
        )
        return

    if item.kind == "wall":
        # Flash urgent red border around viewport
        h, w = canvas.shape[:2]
        cv2.rectangle(canvas, (4, 4), (w - 5, h - 5), ZONE_COLORS[ZONE_DANGER], 8)
        _draw_label_pill(
            canvas,
            f"WALL / OBSTRUCTION VERY CLOSE{dist_txt}",
            max(20, w // 2 - 150),
            max(70, h // 2 - 20),
            (0, 0, 220),
            scale=0.62,
        )
        return

    # Standard object detection
    color = (255, 190, 40) if item.is_held else ZONE_COLORS[item.zone]
    thickness = 3 if (item.zone == ZONE_DANGER or item.is_held) else 2
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
    color_tag = f" [{item.color}]" if item.color else ""
    hold_tag = "HOLDING " if item.is_held else ""
    _draw_label_pill(
        canvas,
        f"{hold_tag}{item.label}{color_tag} {int(item.confidence * 100)}%{dist_txt}",
        x1,
        y1,
        color,
        fg_color=(15, 15, 15) if (item.zone == ZONE_CAUTION or item.is_held) else (255, 255, 255),
    )


def render_hud(
    frame: np.ndarray,
    analysis: FrameAnalysis,
    cfg: DetectorConfig,
    fps: float,
    last_spoken: str,
) -> np.ndarray:
    """Render full ADAS HUD with detections, car parking guides, and alerts."""
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    # Subtle horizon line for floor pit ROI
    roi_y = int(h * cfg.pit_roi_top_ratio)
    if cfg.enable_pit_wall:
        cv2.line(canvas, (0, roi_y), (w, roi_y), (90, 120, 140), 1, cv2.LINE_AA)

    for obj in analysis.objects:
        _draw_detection(canvas, obj)
    for face in analysis.faces:
        _draw_detection(canvas, face)
    for hazard in analysis.hazards:
        _draw_detection(canvas, hazard)

    # Draw connector line from reference person to nearest threat showing person-to-object link
    if analysis.reference_person is not None and analysis.primary_threat is not None:
        rx1, ry1, rx2, ry2 = analysis.reference_person.bbox
        tx1, ty1, tx2, ty2 = analysis.primary_threat.bbox
        p_center = ((rx1 + rx2) // 2, (ry1 + ry2) // 2)
        t_center = ((tx1 + tx2) // 2, (ty1 + ty2) // 2)
        line_col = ZONE_COLORS[analysis.primary_threat.zone]
        cv2.line(canvas, p_center, t_center, line_col, 2, cv2.LINE_AA)
        cv2.circle(canvas, p_center, 5, (220, 175, 45), -1)
        cv2.circle(canvas, t_center, 5, line_col, -1)

    _draw_parking_guides(canvas, analysis)

    # Top semi-transparent status header
    header = canvas.copy()
    cv2.rectangle(header, (0, 0), (w, 48), (18, 20, 26), -1)
    cv2.addWeighted(header, 0.72, canvas, 0.28, 0, canvas)

    zone = analysis.overall_zone
    badge_color = ZONE_COLORS[zone]
    badge_text = "DANGER - STOP!" if zone == ZONE_DANGER else zone
    cv2.rectangle(canvas, (8, 8), (162, 40), badge_color, -1)
    cv2.putText(
        canvas,
        badge_text,
        (16, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (15, 15, 15) if zone == ZONE_CAUTION else (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    ref_tag = f"Ref:{analysis.distance_mode.upper()}"
    if analysis.primary_threat is not None:
        pt = analysis.primary_threat
        d_txt = f"{pt.distance_m:.1f}m" if pt.distance_m is not None else "close"
        summary = f"Nearest: {pt.label.upper()} ({d_txt}, {pt.direction}) | {ref_tag}"
    else:
        summary = f"Path Clear | {ref_tag} | Obj:{len(analysis.objects)} Face:{len(analysis.faces)}"

    cv2.putText(
        canvas,
        summary,
        (172, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (235, 240, 245),
        1,
        cv2.LINE_AA,
    )

    toggles = (
        f"[V]oice:{'ON' if cfg.enable_voice else 'OFF'}  "
        f"[O]bj:{'ON' if cfg.enable_objects else 'OFF'}  "
        f"[F]ace:{'ON' if cfg.enable_faces else 'OFF'}  "
        f"[P]it/Wall:{'ON' if cfg.enable_pit_wall else 'OFF'}  "
        f"FPS:{fps:.1f}"
    )
    cv2.putText(
        canvas,
        toggles,
        (172, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (175, 195, 210),
        1,
        cv2.LINE_AA,
    )

    if last_spoken:
        _draw_label_pill(
            canvas,
            f"Voice: {last_spoken}",
            10,
            h - 24,
            (30, 35, 48),
            fg_color=(160, 240, 255),
            scale=0.45,
        )

    return canvas
