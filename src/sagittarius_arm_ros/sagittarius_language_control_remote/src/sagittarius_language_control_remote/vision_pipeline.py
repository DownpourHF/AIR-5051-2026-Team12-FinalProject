from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from .schemas import BlockObservation


DEFAULT_DEDUPLICATE_CONFIG = {
    "enabled": True,
    "center_distance_px": 22.0,
    "color_score_margin": 0.08,
    "debug_annotations": True,
}


def load_vision_config(path: Path) -> Dict[str, Any]:
    import yaml

    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_runtime_vision_config(config: Dict[str, Any]) -> Dict[str, Any]:
    vision_config = load_vision_config(Path(config["vision"]["vision_config_path"]))
    deduplicate = (config.get("vision") or {}).get("deduplicate")
    if isinstance(deduplicate, dict):
        merged = dict(vision_config.get("deduplicate") or {})
        merged.update(deduplicate)
        vision_config["deduplicate"] = merged
    return vision_config


def color_thresholds(vision_config: Dict[str, Any], colors: Sequence[str] = ("red", "green", "blue")) -> List[Dict[str, Any]]:
    thresholds = []
    for color in colors:
        if color not in vision_config:
            continue
        cfg = vision_config[color]
        thresholds.append(
            {
                "color": color,
                "lower": [cfg["hmin"] / 2.0, cfg["smin"], cfg["vmin"]],
                "upper": [cfg["hmax"] / 2.0, cfg["smax"], cfg["vmax"]],
            }
        )
    return thresholds


def image_to_world(vision_config: Dict[str, Any], image_x: float, image_y: float) -> List[float]:
    regression = vision_config["LinearRegression"]
    world_x = float(regression["k1"]) * float(image_y) + float(regression["b1"])
    world_y = float(regression["k2"]) * float(image_x) + float(regression["b2"])
    return [world_x, world_y]


def world_to_image(vision_config: Dict[str, Any], world_x: float, world_y: float) -> Optional[List[float]]:
    regression = vision_config["LinearRegression"]
    k1 = float(regression["k1"])
    k2 = float(regression["k2"])
    if abs(k1) < 1e-9 or abs(k2) < 1e-9:
        return None
    image_y = (float(world_x) - float(regression["b1"])) / k1
    image_x = (float(world_y) - float(regression["b2"])) / k2
    return [image_x, image_y]


def mask_for_color(cv2, hsv_image, lower, upper):
    import numpy as np

    lower_arr = np.array(lower)
    upper_arr = np.array(upper)
    if lower[0] > upper[0]:
        lower1 = np.array([0, lower[1], lower[2]])
        upper1 = np.array(upper)
        lower2 = np.array(lower)
        upper2 = np.array([180, upper[1], upper[2]])
        mask = cv2.add(cv2.inRange(hsv_image, lower1, upper1), cv2.inRange(hsv_image, lower2, upper2))
    else:
        mask = cv2.inRange(hsv_image, lower_arr, upper_arr)
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    return mask


def deduplicate_config(vision_config: Dict[str, Any]) -> Dict[str, Any]:
    config = dict(DEFAULT_DEDUPLICATE_CONFIG)
    configured = vision_config.get("deduplicate")
    if isinstance(configured, dict):
        config.update(configured)
    config["enabled"] = bool(config.get("enabled", True))
    config["center_distance_px"] = float(config.get("center_distance_px", DEFAULT_DEDUPLICATE_CONFIG["center_distance_px"]))
    config["color_score_margin"] = float(config.get("color_score_margin", DEFAULT_DEDUPLICATE_CONFIG["color_score_margin"]))
    config["debug_annotations"] = bool(config.get("debug_annotations", True))
    return config


def _hue_span(lower_h: float, upper_h: float) -> float:
    if lower_h <= upper_h:
        return max(1.0, upper_h - lower_h)
    return max(1.0, (180.0 - lower_h) + upper_h)


def _hue_center(lower_h: float, upper_h: float) -> float:
    if lower_h <= upper_h:
        return (lower_h + upper_h) / 2.0
    return ((lower_h + upper_h + 180.0) / 2.0) % 180.0


def _circular_hue_distance(a: float, b: float) -> float:
    diff = abs(float(a) - float(b)) % 180.0
    return min(diff, 180.0 - diff)


def _channel_center(lower: float, upper: float) -> float:
    return (float(lower) + float(upper)) / 2.0


def _channel_span(lower: float, upper: float) -> float:
    return max(1.0, float(upper) - float(lower))


def color_match_score(mean_hsv: Sequence[float], threshold: Dict[str, Any]) -> float:
    lower = threshold["lower"]
    upper = threshold["upper"]
    hue_distance = _circular_hue_distance(float(mean_hsv[0]), _hue_center(float(lower[0]), float(upper[0])))
    hue_score = hue_distance / max(1.0, _hue_span(float(lower[0]), float(upper[0])) / 2.0)
    saturation_score = abs(float(mean_hsv[1]) - _channel_center(lower[1], upper[1])) / (_channel_span(lower[1], upper[1]) / 2.0)
    value_score = abs(float(mean_hsv[2]) - _channel_center(lower[2], upper[2])) / (_channel_span(lower[2], upper[2]) / 2.0)
    return 0.65 * hue_score + 0.25 * saturation_score + 0.10 * value_score


def _center_distance(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    ax, ay = a["image_xy"]
    bx, by = b["image_xy"]
    return math.hypot(float(ax) - float(bx), float(ay) - float(by))


def _candidate_sort_key(candidate: Dict[str, Any]):
    return (-float(candidate.get("confidence", 0.0)), -float(candidate.get("area", 0.0)), candidate["block"].color)


def _candidate_scores(candidate: Dict[str, Any], thresholds_by_color: Dict[str, Dict[str, Any]]) -> Dict[str, float]:
    mean_hsv = candidate.get("mean_hsv")
    if not isinstance(mean_hsv, Sequence) or len(mean_hsv) < 3:
        return {candidate["block"].color: 0.0}
    return {
        color: color_match_score(mean_hsv, threshold)
        for color, threshold in thresholds_by_color.items()
    }


def _choose_group_candidate(
    group: Sequence[Dict[str, Any]],
    thresholds_by_color: Dict[str, Dict[str, Any]],
    *,
    color_score_margin: float,
    debug_annotations: bool,
) -> Dict[str, Any]:
    if len(group) == 1:
        selected = dict(group[0])
        if debug_annotations:
            selected.setdefault("deduplicate", {"status": "unique"})
        return selected

    scored = []
    for candidate in group:
        scores = _candidate_scores(candidate, thresholds_by_color)
        color = candidate["block"].color
        scored.append((float(scores.get(color, 999.0)), candidate))
    scored.sort(key=lambda item: (item[0], _candidate_sort_key(item[1])))
    best_score = scored[0][0]
    close_candidates = [candidate for score, candidate in scored if score <= best_score + float(color_score_margin)]
    colors = {candidate["block"].color for candidate in close_candidates}
    if "blue" in colors and "green" in {candidate["block"].color for candidate in group}:
        blue_candidates = [candidate for candidate in close_candidates if candidate["block"].color == "blue"]
        selected = max(blue_candidates, key=lambda item: (float(item.get("confidence", 0.0)), float(item.get("area", 0.0))))
    else:
        selected = max(close_candidates, key=lambda item: (float(item.get("confidence", 0.0)), float(item.get("area", 0.0))))
    selected = dict(selected)
    if debug_annotations:
        merged_colors = sorted({candidate["block"].color for candidate in group})
        selected["deduplicate"] = {
            "status": "merged_duplicate",
            "merged_count": len(group),
            "merged_colors": merged_colors,
            "selected_color": selected["block"].color,
            "reason": "color_conflict %s -> %s" % ("/".join(merged_colors), selected["block"].color),
        }
    return selected


def deduplicate_detections(detections: Sequence[Dict[str, Any]], vision_config: Dict[str, Any]) -> List[Dict[str, Any]]:
    config = deduplicate_config(vision_config)
    if not config["enabled"] or len(detections) <= 1:
        return [dict(item) for item in detections]
    thresholds_by_color = {item["color"]: item for item in color_thresholds(vision_config)}
    groups: List[List[Dict[str, Any]]] = []
    for detection in sorted(detections, key=_candidate_sort_key):
        matched_group = None
        for group in groups:
            if any(_center_distance(detection, existing) <= config["center_distance_px"] for existing in group):
                matched_group = group
                break
        if matched_group is None:
            groups.append([detection])
        else:
            matched_group.append(detection)
    result = [
        _choose_group_candidate(
            group,
            thresholds_by_color,
            color_score_margin=config["color_score_margin"],
            debug_annotations=config["debug_annotations"],
        )
        for group in groups
    ]
    result.sort(key=_candidate_sort_key)
    return result


def _mean_hsv_for_contour(cv2, hsv_image, contour) -> List[float]:
    import numpy as np

    mask = np.zeros(hsv_image.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [contour], -1, 255, -1)
    mean = cv2.mean(hsv_image, mask=mask)
    return [float(mean[0]), float(mean[1]), float(mean[2])]


def detect_blocks_with_overlays(
    image,
    vision_config: Dict[str, Any],
    minimum_area: float,
    confidence_floor: float,
) -> List[Dict[str, Any]]:
    import cv2

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    detections: List[Dict[str, Any]] = []

    for threshold in color_thresholds(vision_config):
        mask = mask_for_color(cv2, hsv, threshold["lower"], threshold["upper"])
        contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            rect = cv2.minAreaRect(contour)
            (xc, yc), (w, h), _ = rect
            area = w * h
            if area < minimum_area:
                continue
            box = cv2.boxPoints(rect)
            world_xy = image_to_world(vision_config, xc, yc)
            mean_hsv = _mean_hsv_for_contour(cv2, hsv, contour)
            block = BlockObservation(
                block_id="%s-%d-%d" % (threshold["color"], round(xc), round(yc)),
                color=threshold["color"],
                image_xy=[float(xc), float(yc)],
                world_xy=world_xy,
                confidence=max(confidence_floor, min(0.99, area / 25000.0)),
            )
            detections.append(
                {
                    "block": block,
                    "bbox": [[int(round(point[0])), int(round(point[1]))] for point in box],
                    "image_xy": [float(xc), float(yc)],
                    "world_xy": world_xy,
                    "confidence": block.confidence,
                    "area": float(area),
                    "mean_hsv": mean_hsv,
                }
            )

    return deduplicate_detections(detections, vision_config)
