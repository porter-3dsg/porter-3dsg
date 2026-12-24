"""Archived RG scoring convention: full-length OBB extents and seeded sampling."""

import numpy as np


def quat_to_matrix(w, x, y, z):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def obb_corners(center, extents, R):
    half = np.asarray(extents, dtype=float) / 2.0
    R = np.asarray(R, dtype=float)
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1)
                      for sz in (-1, 1)], dtype=float)
    return np.asarray(center, dtype=float) + (R @ (signs * half).T).T


def _points_in_obb(pts, center, extents, R):
    d = (pts - np.asarray(center, dtype=float)) @ np.asarray(R, dtype=float)
    return np.all(np.abs(d) <= (np.asarray(extents, dtype=float) / 2.0), axis=1)


def obb_iou(center_a, extents_a, R_a, center_b, extents_b, R_b,
            num_samples=200000, seed=0):
    """Monte-Carlo 3D IoU between two oriented boxes (sampling confined to the
    joint AABB; deterministic given the seed)."""
    corners = np.vstack([
        obb_corners(center_a, extents_a, R_a),
        obb_corners(center_b, extents_b, R_b),
    ])
    lo = corners.min(axis=0) - 1e-3
    hi = corners.max(axis=0) + 1e-3
    rng = np.random.default_rng(seed)
    samples = rng.uniform(lo, hi, (num_samples, 3))
    in_a = _points_in_obb(samples, center_a, extents_a, R_a)
    in_b = _points_in_obb(samples, center_b, extents_b, R_b)
    inter = int(np.sum(in_a & in_b))
    union = int(np.sum(in_a | in_b))
    return inter / union if union else 0.0
