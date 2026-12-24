"""Build the Table 1 object layer from an RG v2 detection dump and a converted ROS bag."""

import argparse
import json
from pathlib import Path

import numpy as np


VIEW_FILTER = dict(max_extent=2.0, max_center_z=8.0, min_px=30)
CLUSTER_ARGS = dict(max_view_extent=VIEW_FILTER["max_extent"], min_obs=5,
                    keep_base=0.25, keep_factor=1.0)
# The full scene graph is used only for reconstructing object arrivals.
# Per-query snapshots use the original unscaled boxes instead.
GRAPH_SCALE = 1.3
SNAPSHOT_SCALE = 1.0


def quat_to_matrix(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def transform(t, q):
    T = np.eye(4)
    T[:3, :3] = quat_to_matrix(q)
    T[:3, 3] = t
    return T


def load_world_to_body(bag_path):
    import rosbag

    stamps, mats = [], []
    with rosbag.Bag(str(bag_path), "r") as bag:
        for _, msg, _ in bag.read_messages(topics=["/tf"]):
            for tr in msg.transforms:
                if tr.header.frame_id == "world" and tr.child_frame_id == "body":
                    stamps.append(tr.header.stamp.to_sec())
                    mats.append(
                        transform(
                            (tr.transform.translation.x,
                             tr.transform.translation.y,
                             tr.transform.translation.z),
                            (tr.transform.rotation.x, tr.transform.rotation.y,
                             tr.transform.rotation.z, tr.transform.rotation.w),
                        )
                    )
    if not stamps:
        raise ValueError(f"No world-to-body transforms in {bag_path}")
    order = np.argsort(stamps)
    return np.asarray(stamps)[order], np.asarray(mats)[order]


def lookup_tf(stamps, mats, t):
    i = int(np.argmin(np.abs(stamps - t)))
    return mats[i]


def matrix_to_quat(R):
    """3x3 rotation -> (w, x, y, z) quaternion."""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def view_obb_world(rec, T_world_cam):
    """Per-view PCA box (dump v2 fields p_c/p_axes/p_e) in world coords."""
    axes_cam = np.asarray(rec["p_axes"], dtype=float).reshape(3, 3)
    center_cam = np.asarray(rec["p_c"], dtype=float)
    extents = np.asarray(rec["p_e"], dtype=float)
    R_wc = T_world_cam[:3, :3]
    center = R_wc @ center_cam + T_world_cam[:3, 3]
    axes = R_wc @ axes_cam  # columns are world-frame axes
    return center, axes, extents


def load_views(dump_path, bag_path):
    """Use the recorded optical pose directly, without another camera transform."""
    stamps, mats = load_world_to_body(bag_path)
    views = []
    with dump_path.open() as records:
        for line in records:
            rec = json.loads(line)
            if (max(rec["e"]) > VIEW_FILTER["max_extent"]
                    or rec["c"][2] > VIEW_FILTER["max_center_z"]
                    or rec["px"] < VIEW_FILTER["min_px"]):
                continue
            if "p_c" not in rec:
                raise ValueError("Missing PCA boxes: use an RG v2 detection dump")
            pose = lookup_tf(stamps, mats, rec["t"])
            center, axes, ext = view_obb_world(rec, pose)
            views.append((
                rec["n"], rec["t"], center, axes, ext, np.asarray(rec["f"]),
                np.asarray(rec.get("fm", rec["f"])), int(rec["px"]),
            ))
    views.sort(key=lambda v: v[1])
    return stamps, views


def cluster_views_obb(views, *, box_scale):
    """Cluster by name and median center; fuse OBBs from the retained views."""
    clusters = []
    for name, t, center, axes, ext, feat, mfeat, px in views:
        if np.max(ext) > VIEW_FILTER["max_extent"]:
            continue
        best, best_d = None, None
        for cl in clusters:
            if cl["name"] != name:
                continue
            radius = max(0.35, 0.75 * float(np.max(cl["med_extent"])))
            d = float(np.linalg.norm(center - cl["med_center"]))
            if d < radius and (best_d is None or d < best_d):
                best, best_d = cl, d
        if best is None:
            clusters.append({
                "name": name, "centers": [center], "axes": [axes],
                "exts": [ext], "feats": [feat], "mfeats": [mfeat],
                "pxs": [px], "ts": [t], "obs": 1,
                "med_center": center, "med_extent": ext,
            })
        else:
            best["centers"].append(center)
            best["axes"].append(axes)
            best["exts"].append(ext)
            best["feats"].append(feat)
            best["mfeats"].append(mfeat)
            best["pxs"].append(px)
            best["ts"].append(t)
            best["obs"] += 1
            best["med_center"] = np.median(np.asarray(best["centers"]), axis=0)
            best["med_extent"] = np.median(np.asarray(best["exts"]), axis=0)

    out = []
    for cl in clusters:
        if cl["obs"] < CLUSTER_ARGS["min_obs"]:
            continue
        centers = np.asarray(cl["centers"])
        med = np.median(centers, axis=0)
        med_e = np.median(np.asarray(cl["exts"]), axis=0)
        keep = np.linalg.norm(centers - med, axis=1) <= max(
            CLUSTER_ARGS["keep_base"], CLUSTER_ARGS["keep_factor"] * float(np.max(med_e)))
        # Robust node box: per-view PCA boxes are accurate (thin axis ~1cm for
        # a knife), but PCA over accumulated corners inflates via position
        # noise. Instead: median per-rank extents + averaged, sign-aligned axes.
        axes_k = np.asarray(cl["axes"])[keep]
        exts_k = np.asarray(cl["exts"])[keep]
        ref = axes_k[0]
        aligned = np.stack([
            A * np.sign(np.einsum("ij,ij->j", A, ref)) for A in axes_k
        ])
        mean_axes = aligned.mean(axis=0)
        u1 = mean_axes[:, 0]
        u1 = u1 / (np.linalg.norm(u1) + 1e-9)
        u3 = mean_axes[:, 2] - float(mean_axes[:, 2] @ u1) * u1
        u3 = u3 / (np.linalg.norm(u3) + 1e-9)
        u2 = np.cross(u3, u1)
        p_axes = np.column_stack([u1, u2, u3])
        center = np.median(centers[keep], axis=0)
        extents = np.median(exts_k, axis=0) * box_scale
        feat = np.asarray(cl["feats"])[keep].mean(axis=0)
        mfeat = np.asarray(cl["mfeats"])[keep].mean(axis=0)
        out.append({
            "name": cl["name"],
            "center": center,
            "axes": p_axes,
            "extents": extents,
            "feat": feat,
            "mfeat": mfeat,
            "obs": int(keep.sum()),
            "px_sum": int(np.asarray(cl["pxs"])[keep].sum()),
            "last_t": max(cl["ts"]),
            "ts": [float(t) for t, k in zip(cl["ts"], keep) if k],
        })
    return out


def make_node_obb(node_id, cl):
    fused = np.asarray(cl["feat"])
    fused = fused / max(np.linalg.norm(fused), 1e-9)
    feat = cl["mfeat"]
    feat = feat / max(np.linalg.norm(feat), 1e-9)
    q = matrix_to_quat(np.asarray(cl["axes"]))
    center = np.asarray(cl["center"]).tolist()
    dims = np.asarray(cl["extents"]).tolist()
    return {
        "id": node_id,
        "layer": 2,
        "attributes": {
            "type": "ObjectNodeAttributes",
            "name": cl["name"],
            # Preserve the capture format: clustering uses names, not label IDs.
            "semantic_label": -1,
            "position": center,
            "num_observations": cl["obs"],
            "is_active": False,
            "is_predicted": False,
            "registered": False,
            "last_update_time_ns": int(cl["last_t"] * 1e9),
            "mesh_connections": [],
            "color": {"r": 130, "g": 26, "b": 50, "a": 255},
            "world_R_object": {"w": float(q[0]), "x": float(q[1]),
                               "y": float(q[2]), "z": float(q[3])},
            "bounding_box": {
                "type": "OBB",
                "world_P_center": center,
                "world_R_center": {"w": float(q[0]), "x": float(q[1]),
                                   "y": float(q[2]), "z": float(q[3])},
                "dimensions": dims,
            },
            "semantic_feature": feat.tolist(),
            "feature_fused": fused.tolist(),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", required=True, type=Path)
    parser.add_argument("--bag", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    _, views = load_views(args.dump, args.bag)
    clusters = cluster_views_obb(views, box_scale=GRAPH_SCALE)
    if not clusters:
        raise ValueError("No objects survived the RG view and cluster filters")
    nodes = [make_node_obb(10**19 + i, cluster) for i, cluster in enumerate(clusters)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"nodes": nodes}, allow_nan=False))
    print(f"{len(views)} filtered views -> {len(nodes)} objects in {args.out}")


if __name__ == "__main__":
    main()
