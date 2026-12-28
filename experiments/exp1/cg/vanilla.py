"""Extract vanilla ConceptGraphs prefix inputs from trusted local mapper outputs.

Only the capture environment needs Open3D and the original pickle dependencies.
The compact replay shares the query embedding and GT with query_<frame>.npz.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import pickle

import numpy as np


def _read(path: Path) -> dict:
    # Local CG captures only. The public archive contains no pickled objects.
    with gzip.open(path, "rb") as stream:
        return pickle.load(stream)


def _bounds(corners: np.ndarray) -> np.ndarray:
    import open3d as o3d

    # Mirror MapObjectList.load_serializable: refit the OBB from the eight
    # serialized corners before the Tier 2 evaluator takes its enclosing AABB.
    box = o3d.geometry.OrientedBoundingBox.create_from_points(
        o3d.utility.Vector3dVector(corners)
    )
    points = np.asarray(box.get_box_points())
    lo, hi = points.min(0), points.max(0)
    center, half = (lo + hi) / 2, np.maximum(hi - lo, 1e-6) / 2
    return np.stack([center - half, center + half])


def measure_end_map(full_map: Path, out: Path) -> None:
    """Measure the archived pre-filter map, not the peak or the .gz file size."""
    data = _read(full_map)
    # Input objects have already gone through CG's to_serializable().
    sizes = [len(pickle.dumps([obj], protocol=5)) for obj in data["objects"]]
    np.save(out / "vanilla_end_bytes.npy", np.array(sizes, dtype=np.int64))


def extract(snapshots: Path, post_map: Path, out: Path) -> None:
    """Keep all saved candidates in their native, snapshot-local index order."""
    meta = json.loads((snapshots / "meta.json").read_text())
    frames = meta["snapshot_frames"]
    if not frames or len(set(frames)) != len(frames) or meta["missing_snapshot_frames"]:
        raise ValueError(f"Missing or duplicate query frames: {snapshots}")
    out.mkdir(parents=True, exist_ok=True)
    samples = []
    for frame in frames:
        data = _read(snapshots / f"frame_{frame:06d}.pkl.gz")
        event, = data["snapshot"]["queries"]
        objects = data["objects"]
        counts = data["mapping_counts"]
        if event["frame_idx"] != frame or len(objects) != counts["saved_objects"]:
            raise ValueError(f"Inconsistent snapshot at {snapshots}, frame {frame}")
        np.savez(
            out / f"vanilla_{frame}.npz",
            text=event["task_text"],
            ids=np.arange(len(objects), dtype=np.int64),
            features=np.asarray([obj["clip_ft"] for obj in objects], dtype=np.float32),
            boxes=np.stack([_bounds(obj["bbox_np"]) for obj in objects]),
        )
        samples.append({"frame": frame, **counts})

    # The peak includes non-query frames and precedes periodic merging. It
    # cannot be inferred from the filtered query snapshots alone.
    post = _read(post_map)
    summary = {
        "final": len(post["objects"]),
        "peak": int(post["mapping_counts"]["peak_raw_objects"]),
        "snapshots": samples,
    }
    (out / "vanilla_counts.json").write_text(json.dumps(summary, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True, help="CG output root")
    parser.add_argument("--out", type=Path, required=True, help="Capture root")
    scenes = ("apartment", "office", "cubicle")
    parser.add_argument("--scenes", nargs="+", choices=scenes, default=scenes)
    args = parser.parse_args()
    for scene in args.scenes:
        root = args.artifacts / scene
        suffix = f"none_adoma_{scene}_stride1_conceptgraphs_multi_prefix"
        extract(
            root / "prefix_snapshots" / suffix,
            root / "pcd_saves" / f"full_pcd_{suffix}_post.pkl.gz",
            args.out / scene,
        )
        measure_end_map(root / "pcd_saves" / f"full_pcd_{suffix}.pkl.gz", args.out / scene)
        print(f"{scene}: saved vanilla inputs to {args.out / scene}")


if __name__ == "__main__":
    main()
