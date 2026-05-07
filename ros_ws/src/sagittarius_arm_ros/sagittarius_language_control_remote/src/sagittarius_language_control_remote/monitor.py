from __future__ import annotations

import logging
import math
import os
import re
import textwrap
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .area_slots import configured_area_slot_map
from .logging_utils import get_logger, log_event
from .r_slot_pyramid import calibration_sample_bounds, point_in_bounds
from .runtime_state import RUNTIME_STATE_FILENAME, load_runtime_state
from .slot_visual_calibration import apply_affine, load_affine_from_slot
from .vision_pipeline import detect_blocks_with_overlays, load_runtime_vision_config, load_vision_config, world_to_image


STATIC_OVERLAY_CONFIG_KEYS = (
    "draw_target_zone",
    "draw_source_zone",
    "draw_build_zone",
    "draw_area_slots",
)


def parse_bool_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def set_static_overlay_config(config: Dict[str, Any], enabled: bool) -> None:
    monitor_config = config.setdefault("monitor", {})
    for key in STATIC_OVERLAY_CONFIG_KEYS:
        monitor_config[key] = bool(enabled)


def target_zone_image_polygon(config: Dict[str, Any], vision_config: Dict[str, Any]) -> Optional[List[Tuple[int, int]]]:
    grid = config["grid"]
    selection = config.get("selection", {})
    margin = float(selection.get("target_zone_margin", 0.03))
    origin_x = float(grid["origin_world"][0])
    origin_y = float(grid["origin_world"][1])
    cell_size = float(grid["cell_size"])
    width = float(selection.get("target_zone_cols", config["workspace"]["max_cols"])) * cell_size
    height = float(selection.get("target_zone_rows", config["workspace"]["max_rows"])) * cell_size
    world_corners = [
        (origin_x - margin, origin_y - margin),
        (origin_x + width + margin, origin_y - margin),
        (origin_x + width + margin, origin_y + height + margin),
        (origin_x - margin, origin_y + height + margin),
    ]
    polygon: List[Tuple[int, int]] = []
    for world_x, world_y in world_corners:
        image_xy = world_to_image(vision_config, world_x, world_y)
        if image_xy is None:
            return None
        polygon.append((int(round(image_xy[0])), int(round(image_xy[1]))))
    return polygon


def source_zone_image_polygon(config: Dict[str, Any], vision_config: Dict[str, Any]) -> Optional[List[Tuple[int, int]]]:
    source_zone = config.get("zones", {}).get("source_zone", {})
    if not source_zone.get("enabled", False):
        return None
    world_corners = [
        (float(source_zone["x_min"]), float(source_zone["y_min"])),
        (float(source_zone["x_max"]), float(source_zone["y_min"])),
        (float(source_zone["x_max"]), float(source_zone["y_max"])),
        (float(source_zone["x_min"]), float(source_zone["y_max"])),
    ]
    polygon: List[Tuple[int, int]] = []
    for world_x, world_y in world_corners:
        image_xy = world_to_image(vision_config, world_x, world_y)
        if image_xy is None:
            return None
        polygon.append((int(round(image_xy[0])), int(round(image_xy[1]))))
    return polygon


def _invert_affine_world_to_image(affine) -> Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]]:
    row_x, row_y = affine
    a, b, c = (float(row_x[0]), float(row_x[1]), float(row_x[2]))
    d, e, f = (float(row_y[0]), float(row_y[1]), float(row_y[2]))
    det = a * e - b * d
    if abs(det) < 1e-9:
        return None
    # Invert [world_x, world_y]^T = A [image_u, image_v]^T + b.
    inv_a = e / det
    inv_b = -b / det
    inv_d = -d / det
    inv_e = a / det
    return (
        (inv_a, inv_b, -(inv_a * c + inv_b * f)),
        (inv_d, inv_e, -(inv_d * c + inv_e * f)),
    )


def _apply_affine_rows(rows, point: Sequence[float]) -> Tuple[float, float]:
    row_u, row_v = rows
    x, y = float(point[0]), float(point[1])
    return (
        row_u[0] * x + row_u[1] * y + row_u[2],
        row_v[0] * x + row_v[1] * y + row_v[2],
    )


def _format_bounds_reason(x: float, y: float, bounds: Tuple[float, float, float, float]) -> str:
    x_min, x_max, y_min, y_max = bounds
    reasons: List[str] = []
    if x < x_min:
        reasons.append("x<%.3f" % x_min)
    if x > x_max:
        reasons.append("x>%.3f" % x_max)
    if y < y_min:
        reasons.append("y<%.3f" % y_min)
    if y > y_max:
        reasons.append("y>%.3f" % y_max)
    return ",".join(reasons) or "outside"


def area_slot_calibration_image_polygon(
    config: Dict[str, Any],
    slot_name: str,
    *,
    margin: float = 0.0,
) -> Optional[List[Tuple[int, int]]]:
    slot = configured_area_slot_map(config).get(slot_name)
    if not slot:
        return None
    affine = load_affine_from_slot(slot)
    if affine is None:
        return None
    bounds = calibration_sample_bounds(slot, margin=margin)
    if bounds is None:
        return None
    inverse = _invert_affine_world_to_image(affine)
    if inverse is None:
        return None
    x_min, x_max, y_min, y_max = bounds
    world_corners = [(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)]
    polygon: List[Tuple[int, int]] = []
    for world_xy in world_corners:
        image_xy = _apply_affine_rows(inverse, world_xy)
        if not all(math.isfinite(value) for value in image_xy):
            return None
        polygon.append((int(round(image_xy[0])), int(round(image_xy[1]))))
    return polygon


def area_slot_candidate_annotations(
    config: Dict[str, Any],
    detections: Sequence[Mapping[str, Any]],
    *,
    slot_names: Iterable[str],
    margin: float = 0.0,
) -> List[Dict[str, Any]]:
    slots = configured_area_slot_map(config)
    annotations: List[Dict[str, Any]] = []
    for slot_name in slot_names:
        slot = slots.get(str(slot_name))
        if not slot:
            continue
        affine = load_affine_from_slot(slot)
        bounds = calibration_sample_bounds(slot, margin=margin) if affine is not None else None
        for detection in detections:
            block = detection.get("block")
            block_id = getattr(block, "block_id", None)
            image_xy = detection.get("image_xy")
            if not block_id or not isinstance(image_xy, Sequence) or len(image_xy) < 2:
                continue
            if affine is None or bounds is None:
                annotations.append(
                    {
                        "block_id": block_id,
                        "slot": slot_name,
                        "status": "rejected",
                        "reason": "%s:no_calibration" % slot_name,
                    }
                )
                continue
            calibrated_xy = apply_affine(affine, image_xy)
            usable = point_in_bounds(calibrated_xy, bounds)
            deduplicate = detection.get("deduplicate") if isinstance(detection, Mapping) else None
            dedup_reason = ""
            if isinstance(deduplicate, Mapping) and deduplicate.get("reason"):
                dedup_reason = " | %s" % deduplicate["reason"]
            reason = (
                "%s usable xy=(%.3f,%.3f)%s" % (slot_name, calibrated_xy[0], calibrated_xy[1], dedup_reason)
                if usable
                else "%s rejected:%s xy=(%.3f,%.3f)"
                % (slot_name, _format_bounds_reason(calibrated_xy[0], calibrated_xy[1], bounds), calibrated_xy[0], calibrated_xy[1])
            )
            annotations.append(
                {
                    "block_id": block_id,
                    "slot": slot_name,
                    "status": "usable" if usable else "rejected",
                    "reason": reason,
                    "calibrated_xy": [float(calibrated_xy[0]), float(calibrated_xy[1])],
                }
            )
    return annotations


def area_slot_summary_lines(annotations: Sequence[Mapping[str, Any]]) -> List[str]:
    counts: Dict[str, Dict[str, int]] = {}
    for annotation in annotations:
        slot = str(annotation.get("slot") or "slot")
        status = str(annotation.get("status") or "unknown")
        counts.setdefault(slot, {"usable": 0, "rejected": 0, "unknown": 0})
        if status in ("usable", "rejected"):
            counts[slot][status] += 1
        else:
            counts[slot]["unknown"] += 1
    lines: List[str] = []
    for slot in sorted(counts):
        item = counts[slot]
        extra = " unknown:%d" % item["unknown"] if item["unknown"] else ""
        lines.append("%s usable:%d rejected:%d%s" % (slot, item["usable"], item["rejected"], extra))
    return lines


def build_runtime_lines(runtime_state: Dict[str, Any], verbose_overlay: bool = True) -> List[str]:
    lines = []
    caption = runtime_state.get("director_caption")
    caption_zh = runtime_state.get("director_caption_zh")
    if caption_zh:
        lines.append(str(caption_zh))
    if caption:
        lines.append(str(caption))
    lines.extend(
        [
            "阶段 Phase: %s" % (runtime_state.get("phase") or "unknown"),
            "步骤 Step: %s" % (runtime_state.get("execution_step") or "-"),
            "目标 Goal: %s" % (runtime_state.get("goal_text") or "-"),
            "当前目标 Target: %s" % (runtime_state.get("current_target_id") or "-"),
            "进度 Progress: %s/%s" % (runtime_state.get("completed_count", 0), runtime_state.get("target_count", 0)),
        ]
    )
    if verbose_overlay:
        selected = runtime_state.get("selected_block") or {}
        lines.extend(
            [
                "已选 Selected: %s" % (selected.get("block_id") or "-"),
                "颜色 Color: %s" % (selected.get("color") or "-"),
                "检测 Detections: %s 可用 Usable: %s" % (
                    runtime_state.get("detected_blocks", 0),
                    runtime_state.get("usable_candidates", 0),
                ),
            ]
        )
    error = runtime_state.get("last_error")
    if error:
        if isinstance(error, dict):
            lines.append("错误 Error: %s" % (error.get("message") or error.get("code") or str(error)))
        else:
            lines.append("错误 Error: %s" % str(error))
    updated_at = runtime_state.get("updated_at")
    if updated_at:
        lines.append("更新时间 Updated: %s" % updated_at)
    return lines


def _contains_non_ascii(text: str) -> bool:
    return any(ord(ch) > 127 for ch in str(text))


_UNICODE_FONT = None


def _load_unicode_font(size: int = 16):
    global _UNICODE_FONT
    if _UNICODE_FONT is not None:
        return _UNICODE_FONT
    try:
        from PIL import ImageFont
    except Exception:
        return None
    font_candidates = [
        os.environ.get("SAGITTARIUS_MONITOR_FONT"),
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
    ]
    for font_path in font_candidates:
        if not font_path:
            continue
        try:
            path = Path(font_path)
            if path.exists():
                _UNICODE_FONT = ImageFont.truetype(str(path), size)
                return _UNICODE_FONT
        except Exception:
            continue
    try:
        _UNICODE_FONT = ImageFont.load_default()
    except Exception:
        _UNICODE_FONT = None
    return _UNICODE_FONT


def _put_text(cv2, frame, text: str, origin: Tuple[int, int], font_scale: float, color: Tuple[int, int, int], thickness: int = 1) -> None:
    text = str(text)
    font_size = max(14, int(round(34 * float(font_scale))))
    font = _load_unicode_font(font_size)
    if font is None:
        cv2.putText(frame, text.encode("ascii", "replace").decode("ascii"), origin, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, max(1, thickness), cv2.LINE_AA)
        return
    try:
        import numpy as np
        from PIL import Image, ImageDraw

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        draw = ImageDraw.Draw(image)
        b, g, r = color
        x, y = int(origin[0]), int(origin[1]) - font_size
        fill = (int(r), int(g), int(b))
        draw.text((x, y), text, font=font, fill=fill)
        frame[:, :, :] = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    except Exception:
        cv2.putText(frame, text.encode("ascii", "replace").decode("ascii"), origin, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)


def _ellipsize(text: str, max_chars: int) -> str:
    text = str(text)
    if len(text) <= max_chars:
        return text
    return text[: max(1, max_chars - 3)] + "..."


def _display_width(text: str) -> int:
    width = 0
    for char in str(text):
        width += 2 if ord(char) > 127 else 1
    return width


def _trim_display_width(text: str, max_width: int) -> str:
    text = str(text)
    if _display_width(text) <= max_width:
        return text
    result: List[str] = []
    width = 0
    for char in text:
        char_width = 2 if ord(char) > 127 else 1
        if width + char_width > max(1, max_width - 3):
            break
        result.append(char)
        width += char_width
    return "".join(result) + "..."


def _wrap_text_line(text: str, max_chars: int, *, hanging_indent: str = "  ") -> List[str]:
    text = str(text)
    if _display_width(text) <= max_chars:
        return [text]
    lines: List[str] = []
    current = ""
    for token in re.findall(r"\S+\s*", text):
        candidate = current + token
        if current and _display_width(candidate.rstrip()) > max_chars:
            lines.append(current.rstrip())
            current = hanging_indent + token.lstrip()
        elif _display_width(token.rstrip()) > max_chars:
            if current:
                lines.append(current.rstrip())
                current = hanging_indent
            chunk = ""
            for char in token.strip():
                if chunk and _display_width(chunk + char) > max_chars:
                    lines.append(chunk)
                    chunk = hanging_indent + char
                else:
                    chunk += char
            current = chunk + (" " if token.endswith(" ") else "")
        else:
            current = candidate
    if current.strip():
        lines.append(current.rstrip())
    return lines or [text]


def _wrap_panel_lines(lines: Sequence[str], max_chars: int) -> List[str]:
    wrapped: List[str] = []
    for line in lines:
        wrapped.extend(_wrap_text_line(str(line), max_chars))
    return wrapped


def _draw_runtime_panel(cv2, frame, lines: List[str]) -> Optional[Tuple[int, int, int, int]]:
    if not lines:
        return None
    line_height = 14
    panel_width = min(frame.shape[1] - 20, 300)
    max_chars = max(26, int(panel_width / 7.2))
    draw_lines = _wrap_panel_lines(lines, max_chars)
    max_lines = max(5, int((frame.shape[0] - 30) / line_height))
    if len(draw_lines) > max_lines:
        draw_lines = list(draw_lines[: max_lines - 1]) + ["..."]
    panel_height = min(frame.shape[0] - 20, 12 + line_height * len(draw_lines))
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_width, 10 + panel_height), (245, 245, 245), -1)
    cv2.addWeighted(overlay, 0.34, frame, 0.66, 0, frame)
    for index, line in enumerate(draw_lines):
        y = 24 + index * line_height
        _put_text(cv2, frame, str(line), (18, y), 0.30, (15, 15, 15), 1)
    return (10, 10, 10 + panel_width, 10 + panel_height)


def _draw_text_panel(cv2, frame, lines: List[str], *, origin: Tuple[int, int], width: int, alpha: float = 0.28) -> Optional[Tuple[int, int, int, int]]:
    if not lines:
        return None
    x0, y0 = origin
    line_height = 14
    max_chars = max(28, int(width / 7.4))
    draw_lines = _wrap_panel_lines(lines, max_chars)
    max_lines = max(4, int((frame.shape[0] - y0 - 18) / line_height))
    if len(draw_lines) > max_lines:
        draw_lines = list(draw_lines[: max_lines - 1]) + ["..."]
    height = min(frame.shape[0] - y0 - 10, 12 + line_height * len(draw_lines))
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + width, y0 + height), (245, 245, 245), -1)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)
    for index, line in enumerate(draw_lines):
        y = y0 + 18 + index * line_height
        _put_text(cv2, frame, str(line), (x0 + 8, y), 0.30, (15, 15, 15), 1)
    return (x0, y0, x0 + width, y0 + height)


def blueprint_panel_layout(frame_width: int, runtime_box: Optional[Tuple[int, int, int, int]]) -> Tuple[Tuple[int, int], int]:
    width = min(260, max(210, int(frame_width) - 20))
    return (max(10, int(frame_width) - width - 10), 10), width


def build_blueprint_lines(runtime_state: Mapping[str, Any]) -> List[str]:
    blueprint = runtime_state.get("blueprint")
    if not isinstance(blueprint, Mapping):
        return []
    lines = [
        "施工蓝图 Blueprint: %s" % (blueprint.get("name") or "structure"),
        "预计抓取 Blocks/Picks: %s" % (blueprint.get("expected_picks") or blueprint.get("target_count") or 0),
    ]
    for item in blueprint.get("layer_counts") or []:
        if isinstance(item, Mapping):
            lines.append("第 %s 层 Layer %s: %s blocks" % (item.get("layer"), item.get("layer"), item.get("blocks")))
    rationale = runtime_state.get("plan_rationale")
    if rationale:
        lines.append("计划理由 Plan rationale: %s" % rationale)
    refill = runtime_state.get("refill_request")
    if isinstance(refill, Mapping) and refill.get("needed"):
        required_color = refill.get("required_color")
        if required_color:
            lines.append("补块 Refill R slot: +%s %s block(s)" % (refill.get("needed"), required_color))
        else:
            lines.append("补块 Refill R slot: +%s block(s)" % refill.get("needed"))
    recovery = runtime_state.get("recovery_status")
    if recovery:
        lines.append("恢复 Recovery: %s" % recovery)
    return lines


def _runtime_image_xy(item: Mapping[str, Any]) -> Optional[Tuple[int, int]]:
    image_xy = item.get("image_xy")
    if not isinstance(image_xy, Sequence) or len(image_xy) < 2:
        return None
    try:
        return int(round(float(image_xy[0]))), int(round(float(image_xy[1])))
    except (TypeError, ValueError):
        return None


def _draw_cross(cv2, frame, center: Tuple[int, int], color: Tuple[int, int, int], *, radius: int = 10) -> None:
    x, y = center
    cv2.line(frame, (x - radius, y), (x + radius, y), color, 2, cv2.LINE_AA)
    cv2.line(frame, (x, y - radius), (x, y + radius), color, 2, cv2.LINE_AA)
    cv2.circle(frame, (x, y), max(3, radius // 3), color, 1, cv2.LINE_AA)


def _move_label_away_from_panels(
    origin: Tuple[int, int],
    *,
    text: str,
    frame_shape: Tuple[int, ...],
    avoid_boxes: Sequence[Optional[Tuple[int, int, int, int]]],
) -> Tuple[int, int]:
    x, y = origin
    approx_width = max(35, int(9 * len(str(text))))
    approx_height = 18
    candidates = [
        (x, y),
        (x, y + 26),
        (x - approx_width - 12, y),
        (x - approx_width - 12, y + 26),
        (x, y - 24),
        (x - approx_width - 12, y - 24),
    ]
    frame_h, frame_w = int(frame_shape[0]), int(frame_shape[1])
    for cx, cy in candidates:
        cx = max(4, min(frame_w - approx_width - 4, int(cx)))
        cy = max(18, min(frame_h - 8, int(cy)))
        label_box = (cx, cy - approx_height, cx + approx_width, cy + 4)
        overlaps = False
        for box in avoid_boxes:
            if not box:
                continue
            if label_box[0] < box[2] and label_box[2] > box[0] and label_box[1] < box[3] and label_box[3] > box[1]:
                overlaps = True
                break
        if not overlaps:
            return cx, cy
    return max(4, min(frame_w - approx_width - 4, int(x))), max(18, min(frame_h - 8, int(y)))


def _source_candidate_overlays_visible(runtime_state: Mapping[str, Any]) -> bool:
    phase = str(runtime_state.get("phase") or "")
    step = str(runtime_state.get("execution_step") or "")
    observe_phases = {
        "r_slot.observing",
        "r_slot.detecting",
        "r_slot.waiting_for_refill",
        "r_slot.color_wait",
    }
    return phase in observe_phases or "observe_R" in step or "vision_frame" in step


def draw_runtime_action_overlay(
    cv2,
    frame,
    runtime_state: Mapping[str, Any],
    *,
    avoid_boxes: Sequence[Optional[Tuple[int, int, int, int]]] = (),
    draw_place_target_overlay: bool = False,
) -> None:
    if _source_candidate_overlays_visible(runtime_state):
        for candidate in runtime_state.get("candidate_overlays") or []:
            if not isinstance(candidate, Mapping):
                continue
            center = _runtime_image_xy(candidate)
            if center is None:
                continue
            label = "#%s" % candidate.get("index", "?")
            color = (70, 220, 255) if candidate.get("status", "usable") == "usable" else (130, 130, 130)
            cv2.circle(frame, center, 12, color, 2, cv2.LINE_AA)
            cv2.putText(frame, label, (center[0] + 10, center[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)

        selected_pick = runtime_state.get("selected_pick")
        if isinstance(selected_pick, Mapping):
            center = _runtime_image_xy(selected_pick)
            if center is not None:
                _draw_cross(cv2, frame, center, (0, 255, 255), radius=14)
                label = "PICK #%s" % (selected_pick.get("index") or "?")
                origin = _move_label_away_from_panels(
                    (center[0] + 14, center[1] + 18),
                    text=label,
                    frame_shape=frame.shape,
                    avoid_boxes=avoid_boxes,
                )
                cv2.putText(frame, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)

    place_target = runtime_state.get("current_place_target")
    if draw_place_target_overlay and isinstance(place_target, Mapping):
        center = _runtime_image_xy(place_target)
        if center is not None:
            _draw_cross(cv2, frame, center, (255, 80, 255), radius=11)
            label = "PLACE %s" % (place_target.get("label") or "target")
            origin = _move_label_away_from_panels(
                (center[0] + 12, center[1] + 16),
                text=label,
                frame_shape=frame.shape,
                avoid_boxes=avoid_boxes,
            )
            cv2.putText(frame, label, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 80, 255), 2, cv2.LINE_AA)


def draw_monitor_overlay(
    frame,
    detections: List[Dict[str, Any]],
    runtime_state: Dict[str, Any],
    *,
    polygon: Optional[List[Tuple[int, int]]] = None,
    source_polygon: Optional[List[Tuple[int, int]]] = None,
    area_slot_polygons: Optional[Dict[str, List[Tuple[int, int]]]] = None,
    area_candidate_annotations: Optional[List[Dict[str, Any]]] = None,
    verbose_overlay: bool = True,
    draw_candidate_reasons: bool = True,
    draw_place_target_overlay: bool = False,
) -> None:
    import cv2
    import numpy as np

    cv2.putText(
        frame,
        time.strftime("%Y-%m-%d %H:%M:%S"),
        (20, frame.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    if polygon:
        cv2.polylines(frame, [np.array(polygon, dtype=np.int32)], True, (0, 255, 255), 2)
        cv2.putText(frame, "target zone", polygon[0], cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    if source_polygon:
        cv2.polylines(frame, [np.array(source_polygon, dtype=np.int32)], True, (255, 255, 0), 2)
        cv2.putText(frame, "source zone", source_polygon[0], cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
    for slot_name, slot_polygon in (area_slot_polygons or {}).items():
        if not slot_polygon:
            continue
        cv2.polylines(frame, [np.array(slot_polygon, dtype=np.int32)], True, (0, 165, 255), 2)
        cv2.putText(
            frame,
            "%s calibrated bounds" % slot_name,
            slot_polygon[0],
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 165, 255),
            1,
            cv2.LINE_AA,
        )
    annotation_by_id = {
        item.get("block_id"): item
        for item in (runtime_state.get("candidate_annotations") or [])
        if item.get("block_id")
    }
    for item in area_candidate_annotations or []:
        block_id = item.get("block_id")
        if block_id:
            annotation_by_id[block_id] = item
    for detection in detections:
        bbox = detection["bbox"]
        color_name = detection["block"].color
        annotation = annotation_by_id.get(detection["block"].block_id, {})
        status = annotation.get("status", "usable")
        draw_color = {"red": (0, 0, 255), "green": (0, 255, 0), "blue": (255, 0, 0)}.get(color_name, (255, 255, 255))
        if status == "rejected":
            draw_color = (120, 120, 120)
        cv2.polylines(frame, [np.array(bbox, dtype=np.int32)], True, draw_color, 2)
        x = min(point[0] for point in bbox)
        y = min(point[1] for point in bbox)
        label = "%s %s [%s]" % (color_name, detection["block"].block_id, status)
        cv2.putText(frame, label, (x, max(15, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, draw_color, 1, cv2.LINE_AA)
        if verbose_overlay:
            details = "img=(%.0f, %.0f) world=(%.3f, %.3f)" % (
                detection["image_xy"][0],
                detection["image_xy"][1],
                detection["world_xy"][0],
                detection["world_xy"][1],
            )
            cv2.putText(frame, details, (x, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, draw_color, 1, cv2.LINE_AA)
            if draw_candidate_reasons and annotation.get("reason"):
                cv2.putText(frame, annotation["reason"], (x, y + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.4, draw_color, 1, cv2.LINE_AA)
    panel_lines = build_runtime_lines(runtime_state, verbose_overlay=verbose_overlay)
    if verbose_overlay and area_candidate_annotations:
        panel_lines.extend(area_slot_summary_lines(area_candidate_annotations))
    runtime_box = _draw_runtime_panel(cv2, frame, panel_lines)
    blueprint_origin, blueprint_width = blueprint_panel_layout(frame.shape[1], runtime_box)
    blueprint_box = _draw_text_panel(cv2, frame, build_blueprint_lines(runtime_state), origin=blueprint_origin, width=blueprint_width, alpha=0.32)
    draw_runtime_action_overlay(
        cv2,
        frame,
        runtime_state,
        avoid_boxes=(runtime_box, blueprint_box),
        draw_place_target_overlay=draw_place_target_overlay,
    )


class RemoteCameraMonitor:
    def __init__(self, config: Dict[str, Any], *, verbose_overlay: bool = True, save_frames: Optional[bool] = None):
        self.config = config
        self.monitor_config = dict(config.get("monitor", {}))
        if save_frames is not None:
            self.monitor_config["save_frames"] = save_frames
        self.verbose_overlay = verbose_overlay
        self.logger = get_logger("monitor")
        self.cache_dir = Path(config["cache_dir"]).expanduser()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.runtime_state_path = self.cache_dir / RUNTIME_STATE_FILENAME
        save_dir = self.monitor_config.get("save_dir") or str(self.cache_dir / "monitor_frames")
        self.save_dir = Path(save_dir).expanduser()
        if self.monitor_config.get("save_frames", False):
            self.save_dir.mkdir(parents=True, exist_ok=True)
        self.window_name = self.monitor_config.get("window_name", "Sagittarius Remote Camera Monitor")
        self.vision_config = load_runtime_vision_config(config)
        log_event(self.logger, logging.INFO, "monitor.vision_config_loaded")
        self.polygon = target_zone_image_polygon(config, self.vision_config)
        self.source_polygon = source_zone_image_polygon(config, self.vision_config)
        self.area_slot_names = [str(name) for name in self.monitor_config.get("area_slot_names", ["R"]) if str(name)]
        self.area_slot_calibration_margin = float(self.monitor_config.get("area_slot_calibration_margin", 0.02))
        self.area_slot_polygons = {
            slot_name: area_slot_calibration_image_polygon(config, slot_name, margin=self.area_slot_calibration_margin)
            for slot_name in self.area_slot_names
        }
        log_event(self.logger, logging.INFO, "monitor.polygons_loaded", area_slots=",".join(self.area_slot_names))
        self._frame_lock = threading.Lock()
        self._latest_frame = None
        self._frame_index = 0
        self._init_ros()

    def _init_ros(self) -> None:
        import rospy
        from cv_bridge import CvBridge
        from sensor_msgs.msg import Image

        self.rospy = rospy
        self.bridge = CvBridge()
        if not rospy.core.is_initialized():
            rospy.init_node("sagittarius_remote_camera_monitor", anonymous=True)
        self.Image = Image
        rospy.Subscriber(self.config["image_topic"], Image, self._image_callback, queue_size=1)
        log_event(
            self.logger,
            logging.INFO,
            "monitor.subscribed",
            image_topic=self.config["image_topic"],
            runtime_state_path=str(self.runtime_state_path),
        )

    def _image_callback(self, message) -> None:
        try:
            frame = self.bridge.imgmsg_to_cv2(message, "bgr8")
        except Exception as exc:
            log_event(self.logger, logging.WARNING, "monitor.image_decode_failed", error=str(exc))
            return
        with self._frame_lock:
            if self._latest_frame is None:
                log_event(self.logger, logging.INFO, "monitor.first_frame", width=frame.shape[1], height=frame.shape[0])
            self._latest_frame = frame

    def _latest_runtime_state(self) -> Dict[str, Any]:
        return load_runtime_state(self.runtime_state_path)

    def _save_frame(self, frame) -> None:
        import cv2

        if not self.monitor_config.get("save_frames", False):
            return
        frame_path = self.save_dir / ("monitor_%06d.png" % self._frame_index)
        cv2.imwrite(str(frame_path), frame)

    def run(self) -> None:
        import cv2

        rate = self.rospy.Rate(float(self.monitor_config.get("refresh_hz", 10)))
        draw_detections = self.monitor_config.get("draw_detections", True)
        draw_target_zone = self.monitor_config.get("draw_target_zone", True)
        draw_source_zone = self.monitor_config.get("draw_source_zone", True) and self.monitor_config.get("draw_build_zone", True)
        draw_candidate_reasons = self.monitor_config.get("draw_candidate_reasons", True)
        draw_runtime_state = self.monitor_config.get("draw_runtime_state", True)
        draw_area_slots = self.monitor_config.get("draw_area_slots", True)
        draw_place_target_overlay = self.monitor_config.get("draw_place_target_overlay", False)
        log_event(
            self.logger,
            logging.INFO,
            "monitor.started",
            refresh_hz=self.monitor_config.get("refresh_hz", 10),
            verbose_overlay=self.verbose_overlay,
            save_frames=self.monitor_config.get("save_frames", False),
        )
        log_event(self.logger, logging.INFO, "monitor.creating_window", display=os.environ.get("DISPLAY", ""))
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(
            self.window_name,
            int(self.monitor_config.get("window_width", 1120)),
            int(self.monitor_config.get("window_height", 840)),
        )
        log_event(self.logger, logging.INFO, "monitor.window_ready", window_name=self.window_name)
        try:
            while not self.rospy.is_shutdown():
                with self._frame_lock:
                    if self._latest_frame is None:
                        rate.sleep()
                        continue
                    frame = self._latest_frame.copy()
                detections = []
                if draw_detections:
                    detections = detect_blocks_with_overlays(
                        frame,
                        self.vision_config,
                        float(self.config["vision"]["minimum_contour_area"]),
                        float(self.config["vision"]["confidence_floor"]),
                    )
                runtime_state = self._latest_runtime_state() if draw_runtime_state else {}
                polygon = self.polygon if draw_target_zone else None
                source_polygon = self.source_polygon if draw_source_zone else None
                area_slot_polygons = self.area_slot_polygons if draw_area_slots else None
                area_annotations = (
                    area_slot_candidate_annotations(
                        self.config,
                        detections,
                        slot_names=self.area_slot_names,
                        margin=self.area_slot_calibration_margin,
                    )
                    if draw_area_slots and draw_candidate_reasons
                    else None
                )
                draw_monitor_overlay(
                    frame,
                    detections,
                    runtime_state,
                    polygon=polygon,
                    source_polygon=source_polygon,
                    area_slot_polygons=area_slot_polygons,
                    area_candidate_annotations=area_annotations,
                    verbose_overlay=self.verbose_overlay,
                    draw_candidate_reasons=draw_candidate_reasons,
                    draw_place_target_overlay=draw_place_target_overlay,
                )
                self._save_frame(frame)
                self._frame_index += 1
                cv2.imshow(self.window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    log_event(self.logger, logging.INFO, "monitor.exit_requested", key=key)
                    break
                rate.sleep()
        finally:
            cv2.destroyAllWindows()
            log_event(self.logger, logging.INFO, "monitor.stopped")
