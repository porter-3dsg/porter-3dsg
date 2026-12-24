from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np


def _float_list(value: Any, *, size: int | None = None) -> list[float]:
    if value is None:
        raise ValueError("Expected a numeric sequence, got None.")
    values = [float(item) for item in list(value)]
    if size is not None and len(values) < size:
        raise ValueError(f"Expected at least {size} values, got {len(values)}.")
    return values[:size] if size is not None else values


def _rotation_wxyz(value: Any) -> list[float] | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        return [float(value.get(key, 0.0)) for key in ("w", "x", "y", "z")]
    return _float_list(value, size=4)


def _rotation_matrix(rotation_wxyz: list[float] | None) -> np.ndarray:
    if rotation_wxyz is None:
        return np.eye(3, dtype=float)
    quaternion = np.asarray(rotation_wxyz, dtype=float).reshape(4)
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1e-8:
        return np.eye(3, dtype=float)
    w, x, y, z = (quaternion / norm).tolist()
    return np.asarray(
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ],
            [
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ],
            [
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ],
        dtype=float,
    )


@dataclass(frozen=True, slots=True)
class Box3D:
    center: list[float]
    extents: list[float]
    rotation_wxyz: list[float] | None = None
    label: str | None = None

    @classmethod
    def from_mapping(
        cls,
        payload: Mapping[str, Any],
        *,
        label: str | None = None,
    ) -> "Box3D":
        center = _float_list(payload.get("center"), size=3)
        extents = [
            max(float(item), 1e-6)
            for item in _float_list(payload.get("extents"), size=3)
        ]
        rotation = payload.get("rotation_wxyz", payload.get("rotation"))
        return cls(
            center=center,
            extents=extents,
            rotation_wxyz=_rotation_wxyz(rotation),
            label=label if label is not None else payload.get("label"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "center": [float(item) for item in self.center],
            "extents": [float(item) for item in self.extents],
            "rotation_wxyz": (
                None
                if self.rotation_wxyz is None
                else [float(item) for item in self.rotation_wxyz]
            ),
            "label": self.label,
        }

    def aabb_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        center = np.asarray(self.center, dtype=float).reshape(3)
        extents = np.maximum(
            np.asarray(self.extents, dtype=float).reshape(3),
            1e-6,
        )
        half_axes = np.abs(_rotation_matrix(self.rotation_wxyz)) @ (0.5 * extents)
        return center - half_axes, center + half_axes

    def contains_points(
        self,
        points: np.ndarray,
        *,
        eps: float = 1e-8,
    ) -> np.ndarray:
        """Return whether world-frame samples lie inside this oriented box."""

        samples = np.asarray(points, dtype=float).reshape(-1, 3)
        center = np.asarray(self.center, dtype=float).reshape(1, 3)
        half = 0.5 * np.asarray(self.extents, dtype=float).reshape(1, 3) + float(eps)
        rotation = _rotation_matrix(self.rotation_wxyz)
        local = (samples - center) @ rotation
        return np.all(np.abs(local) <= half, axis=1)


def aabb_iou_3d(prediction: Box3D, target: Box3D) -> float:
    pred_min, pred_max = prediction.aabb_bounds()
    target_min, target_max = target.aabb_bounds()
    intersection_min = np.maximum(pred_min, target_min)
    intersection_max = np.minimum(pred_max, target_max)
    intersection = np.maximum(intersection_max - intersection_min, 0.0)
    intersection_volume = float(np.prod(intersection))
    if intersection_volume <= 0.0:
        return 0.0
    prediction_volume = float(np.prod(np.maximum(pred_max - pred_min, 0.0)))
    target_volume = float(np.prod(np.maximum(target_max - target_min, 0.0)))
    union_volume = prediction_volume + target_volume - intersection_volume
    return float(intersection_volume / max(union_volume, 1e-8))


def _is_identity_rotation(
    rotation_wxyz: list[float] | None,
    *,
    atol: float = 1e-5,
) -> bool:
    if rotation_wxyz is None:
        return True
    rotation = np.asarray(rotation_wxyz, dtype=float).reshape(4)
    norm = float(np.linalg.norm(rotation))
    if norm <= 1e-8:
        return True
    rotation = rotation / norm
    identity = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=float)
    return bool(
        np.allclose(rotation, identity, atol=atol)
        or np.allclose(rotation, -identity, atol=atol)
    )


def _voxel_grid_counts(
    union_span: np.ndarray,
    *,
    min_extent: float,
    max_total_cells: int = 250_000,
) -> np.ndarray:
    finite_span = np.maximum(np.asarray(union_span, dtype=float), 1e-6)
    desired_step = min(max(float(min_extent) / 24.0, 0.01), 0.05)
    counts = np.maximum(np.ceil(finite_span / desired_step).astype(int), 1)
    total = int(np.prod(counts))
    if total > max_total_cells:
        scale = float((total / max_total_cells) ** (1.0 / 3.0))
        counts = np.maximum(np.ceil(counts / scale).astype(int), 1)
    return counts


def approximate_iou_3d(prediction: Box3D, target: Box3D) -> float:
    """JITOMA Tier-3 IoU, including its voxelized oriented-box fallback.

    ConceptGraphs predictions are axis-aligned, while Tier-3 ground truth uses
    full oriented boxes.  Using only their enclosing AABBs would silently
    change the benchmark metric, so this mirrors the reference evaluator.
    """

    if _is_identity_rotation(prediction.rotation_wxyz) and _is_identity_rotation(
        target.rotation_wxyz
    ):
        return aabb_iou_3d(prediction, target)

    pred_min, pred_max = prediction.aabb_bounds()
    target_min, target_max = target.aabb_bounds()
    if np.any(np.minimum(pred_max, target_max) <= np.maximum(pred_min, target_min)):
        return 0.0
    union_min = np.minimum(pred_min, target_min)
    union_max = np.maximum(pred_max, target_max)
    union_span = np.maximum(union_max - union_min, 1e-6)
    min_extent = min(
        float(np.min(np.maximum(np.asarray(prediction.extents), 1e-6))),
        float(np.min(np.maximum(np.asarray(target.extents), 1e-6))),
    )
    counts = _voxel_grid_counts(union_span, min_extent=min_extent)
    step = union_span / counts.astype(float)
    xs = union_min[0] + (np.arange(int(counts[0])) + 0.5) * step[0]
    ys = union_min[1] + (np.arange(int(counts[1])) + 0.5) * step[1]
    zs = union_min[2] + (np.arange(int(counts[2])) + 0.5) * step[2]
    grid_x, grid_y, grid_z = np.meshgrid(xs, ys, zs, indexing="ij")
    samples = np.stack(
        [grid_x.reshape(-1), grid_y.reshape(-1), grid_z.reshape(-1)], axis=1
    )
    pred_inside = prediction.contains_points(samples)
    target_inside = target.contains_points(samples)
    intersection_count = int(np.count_nonzero(pred_inside & target_inside))
    if intersection_count <= 0:
        return 0.0
    union_count = (
        int(np.count_nonzero(pred_inside))
        + int(np.count_nonzero(target_inside))
        - intersection_count
    )
    return 0.0 if union_count <= 0 else float(intersection_count / union_count)
