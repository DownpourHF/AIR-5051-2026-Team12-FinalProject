from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Sequence, Tuple


Point2 = Tuple[float, float]
Affine2 = Tuple[Tuple[float, float, float], Tuple[float, float, float]]


class SlotCalibrationError(ValueError):
    pass


def _det3(matrix: Sequence[Sequence[float]]) -> float:
    a, b, c = matrix[0]
    d, e, f = matrix[1]
    g, h, i = matrix[2]
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def _solve3(matrix: Sequence[Sequence[float]], values: Sequence[float]) -> Tuple[float, float, float]:
    det = _det3(matrix)
    if abs(det) < 1e-9:
        raise SlotCalibrationError("calibration image points are collinear or too close")
    cols = []
    for col in range(3):
        replaced = [list(row) for row in matrix]
        for row_index in range(3):
            replaced[row_index][col] = float(values[row_index])
        cols.append(_det3(replaced) / det)
    return cols[0], cols[1], cols[2]


def affine_from_three_samples(samples: Sequence[Mapping[str, Sequence[float]]]) -> Affine2:
    if len(samples) != 3:
        raise SlotCalibrationError("exactly three calibration samples are required")
    return affine_from_samples(samples)


def _normal_equations(samples: Sequence[Mapping[str, Sequence[float]]], axis: int):
    ata = [[0.0, 0.0, 0.0] for _ in range(3)]
    atb = [0.0, 0.0, 0.0]
    for sample in samples:
        image_xy = sample.get("image_xy")
        world_xy = sample.get("world_xy")
        if not image_xy or not world_xy or len(image_xy) < 2 or len(world_xy) < 2:
            raise SlotCalibrationError("each sample must include image_xy and world_xy")
        row = [float(image_xy[0]), float(image_xy[1]), 1.0]
        value = float(world_xy[axis])
        for r in range(3):
            atb[r] += row[r] * value
            for c in range(3):
                ata[r][c] += row[r] * row[c]
    return ata, atb


def affine_from_samples(samples: Sequence[Mapping[str, Sequence[float]]]) -> Affine2:
    if len(samples) < 3:
        raise SlotCalibrationError("at least three calibration samples are required")
    matrix_x, values_x = _normal_equations(samples, 0)
    matrix_y, values_y = _normal_equations(samples, 1)
    return _solve3(matrix_x, values_x), _solve3(matrix_y, values_y)


def _validated_samples(samples: Sequence[Mapping[str, Sequence[float]]]) -> List[Dict[str, List[float]]]:
    if len(samples) < 3:
        raise SlotCalibrationError("at least three calibration samples are required")
    result = []
    image_matrix = []
    for sample in samples:
        image_xy = sample.get("image_xy")
        world_xy = sample.get("world_xy")
        if not image_xy or not world_xy or len(image_xy) < 2 or len(world_xy) < 2:
            raise SlotCalibrationError("each sample must include image_xy and world_xy")
        clean = {
            "image_xy": [float(image_xy[0]), float(image_xy[1])],
            "world_xy": [float(world_xy[0]), float(world_xy[1])],
        }
        image_matrix.append([clean["image_xy"][0], clean["image_xy"][1], 1.0])
        result.append(clean)
    if abs(_det3(image_matrix[:3])) < 1e-9 and len(samples) == 3:
        raise SlotCalibrationError("calibration image points are collinear or too close")
    return result


def apply_affine(affine: Affine2, image_xy: Sequence[float]) -> Point2:
    u, v = float(image_xy[0]), float(image_xy[1])
    row_x, row_y = affine
    x = row_x[0] * u + row_x[1] * v + row_x[2]
    y = row_y[0] * u + row_y[1] * v + row_y[2]
    return x, y


def calibration_config_fragment(samples: Sequence[Mapping[str, Sequence[float]]]) -> Dict[str, object]:
    clean_samples = _validated_samples(samples)
    affine = affine_from_samples(clean_samples)
    return {
        "mode": "image_to_world_affine",
        "samples": [
            {
                "image_xy": list(sample["image_xy"]),
                "world_xy": list(sample["world_xy"]),
            }
            for sample in clean_samples
        ],
        "affine": [[float(value) for value in row] for row in affine],
    }


def load_affine_from_slot(slot: Mapping[str, object]) -> Affine2 | None:
    calibration = slot.get("visual_calibration")
    if not isinstance(calibration, Mapping):
        return None
    affine = calibration.get("affine")
    if not isinstance(affine, Sequence) or len(affine) < 2:
        return None
    row_x = tuple(float(value) for value in affine[0][:3])
    row_y = tuple(float(value) for value in affine[1][:3])
    if len(row_x) != 3 or len(row_y) != 3:
        return None
    return row_x, row_y
