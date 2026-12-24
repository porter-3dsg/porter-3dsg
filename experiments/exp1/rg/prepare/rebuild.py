"""Build Table 1 replay inputs from RG captures, not from a precomputed plan."""

import argparse
from bisect import bisect_right
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

if __package__:
    from . import inject_detections as rg
else:
    import inject_detections as rg


SCENES = ("apartment", "office", "cubicle")
BYTES_PER_POINT = 12  # xyz float32, one point per retained mask pixel
CLIP_MODEL = "ViT-H-14/laion2B-s32B-b79K"
_LEADING_TOKENS = (
    "get", "find", "bring", "move", "clean", "fetch", "grab", "take",
    "retrieve", "locate", "wash", "place", "put", "remove", "pick up",
    "turn on", "turn off", "open", "close",
)
_DETERMINERS = ("a", "an", "the", "all", "some", "me", "any", "that", "this")


def strip_task(text):
    """Strip a leading imperative verb phrase + determiners from a task."""
    t = text.strip()
    changed = True
    while changed:
        changed = False
        low = t.lower()
        for tok in _LEADING_TOKENS:
            if low.startswith(tok + " "):
                t = t[len(tok):].strip()
                changed = True
                break
        for det in _DETERMINERS:
            low = t.lower()
            if low.startswith(det + " "):
                t = t[len(det):].strip()
                changed = True
                break
    return t


def load_queries(annotations, scene):
    timeline = yaml.safe_load((annotations / "tier2_multi" / f"{scene}.yaml").read_text())
    return [
        {
            "query_id": event["query_id"],
            "frame": int(event["frame"]),
            "task_id": event.get("task_id"),
            "task_text": event["task_text"],
            "query_text": strip_task(event["task_text"]),
        }
        for event in timeline["events"] if event["type"] == "query"
    ]


def query_features(args, scene, queries):
    if args.query_cache:
        prefix = args.query_cache / f"queries_{scene}"
        meta = json.loads(prefix.with_suffix(".json").read_text())
        if meta["tier2"] != queries or meta.get("clip_model") != CLIP_MODEL:
            raise ValueError(f"{scene}: cached queries have a different schedule or model")
        with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as arrays:
            features = arrays["tier2"]
    else:
        import open_clip
        import torch

        model, _, _ = open_clip.create_model_and_transforms(
            "ViT-H-14", pretrained=str(args.clip_pretrained.resolve(strict=True)),
            device=args.device,
        )
        tokenizer = open_clip.get_tokenizer("ViT-H-14")
        tokens = tokenizer([q["query_text"] for q in queries]).to(args.device)
        model.eval()
        with torch.no_grad():
            vectors = model.encode_text(tokens)
            vectors = vectors / vectors.norm(dim=-1, keepdim=True)
        features = vectors.cpu().numpy().astype(np.float32)
    if features.shape != (len(queries), 1024) or not np.isfinite(features).all():
        raise ValueError(f"{scene}: expected one finite ViT-H-14 vector per query")
    return features


def manifest(scene, graph, dump, bag, views):
    """Check the reconstructed full-scene clusters against the exported object layer."""
    graph_bytes = graph.read_bytes()
    nodes = json.loads(graph_bytes)["nodes"]
    clusters = rg.cluster_views_obb(views, box_scale=rg.GRAPH_SCALE)
    if not clusters or len(clusters) != len(nodes):
        raise ValueError(f"{scene}: {len(clusters)} clusters for {len(nodes)} graph nodes")

    objects = []
    for i, (node, cluster) in enumerate(zip(nodes, clusters)):
        attrs = node["attributes"]
        if (attrs["num_observations"] != cluster["obs"]
                or attrs["name"] != cluster["name"]):
            raise ValueError(f"{scene}: node {i} does not match the captured observations")
        feature = np.asarray(attrs["semantic_feature"])
        if feature.shape != (1024,) or not np.isfinite(feature).all() or not feature.any():
            raise ValueError(f"{scene}: invalid CLIP vector on node {i}")
        objects.append({
            "object_id": node["id"],
            "embedding_row": i,
            "name": attrs["name"],
            "n_views": cluster["obs"],
            "px_sum": float(cluster["px_sum"]),
            "payload_nbytes": cluster["px_sum"] * BYTES_PER_POINT,
            "member_ts": cluster["ts"],
            "last_ts": cluster["last_t"],
        })
    return {
        "schema_version": 2,
        "arrival_rule": "5th kept-member timestamp (min_obs=5 proxy)",
        "scene_id": scene,
        "scene_revision": "sha256:" + hashlib.sha256(graph_bytes).hexdigest(),
        "source_graph": graph.name,
        "source_dump": dump.name,
        "source_bag": bag.name,
        "payload_definition": "xyz_float32_independent_object_v1 (12 bytes per accumulated mask pixel)",
        "bytes_per_point": BYTES_PER_POINT,
        "cluster_args": dict(rg.CLUSTER_ARGS, box_scale=rg.GRAPH_SCALE),
        "view_filter": rg.VIEW_FILTER,
        "n_objects": len(objects),
        "budget_full_bytes": sum(o["payload_nbytes"] for o in objects),
        "objects": objects,
    }


def snapshots(scene, views, queries, times):
    """Recluster only the prefix up to and including each query timestamp."""
    view_times = [view[1] for view in views]
    index = {}
    ids, feats, centers, extents, axes, payloads, obs = [], [], [], [], [], [], []
    for query in queries:
        key = query["query_id"]
        end = bisect_right(view_times, times[key])
        clusters = rg.cluster_views_obb(views[:end], box_scale=rg.SNAPSHOT_SCALE)
        index[key] = {
            "start": len(ids),
            "count": len(clusters),
            "frame": query["frame"],
            "task_text": query["task_text"],
            "query_text": query["query_text"],
            "n_views": end,
        }
        for i, cluster in enumerate(clusters):
            feat = cluster["mfeat"]
            norm = np.linalg.norm(feat)
            if feat.shape != (1024,) or not np.isfinite(norm) or norm == 0:
                raise ValueError(f"{key}: invalid CLIP vector on node {i}")
            ids.append(10**18 + i)  # IDs are local to this prefix.
            feats.append(feat / norm)
            centers.append(cluster["center"])
            extents.append(cluster["extents"])
            axes.append(cluster["axes"])
            payloads.append(cluster["px_sum"] * BYTES_PER_POINT)
            obs.append(cluster["obs"])
        print(f"[snapshot] {key}: {len(clusters)} objects from {end} views")

    settings = dict(rg.CLUSTER_ARGS, box_scale=rg.SNAPSHOT_SCALE)
    meta = {
        "scene": scene,
        "bytes_per_point": BYTES_PER_POINT,
        "payload_definition": "xyz_float32_independent_object_v1",
        "cluster_args": {k: str(v) for k, v in settings.items()},
        "queries": index,
    }
    arrays = {
        "ids": np.asarray(ids, dtype=np.int64),
        "feats": np.asarray(feats, dtype=np.float32).reshape(-1, 1024),
        "centers": np.asarray(centers, dtype=np.float64).reshape(-1, 3),
        "extents": np.asarray(extents, dtype=np.float64).reshape(-1, 3),
        "axes": np.asarray(axes, dtype=np.float64).reshape(-1, 3, 3),
        "payload": np.asarray(payloads, dtype=np.int64),
        "obs": np.asarray(obs, dtype=np.int64),
    }
    return meta, arrays


def rebuild(args, scene):
    graph = args.artifacts / f"detections_obb_mask_{scene}_h14.json"
    dump = args.artifacts / f"detections_dump_v2_{scene}_h14.jsonl"
    bag = args.artifacts / "bags" / f"{scene}_hydra.bag"
    report = args.baseline_reports / scene / "efficiency.json"
    tpf = json.loads(report.read_text())["metrics"]["tpf_s_per_frame"]
    queries = load_queries(args.annotations, scene)
    stamps, views = rg.load_views(dump, bag)
    if not queries or max(q["frame"] for q in queries) >= len(stamps):
        raise ValueError(f"{scene}: missing queries or incomplete world-to-body timeline")
    times = {q["query_id"]: float(stamps[q["frame"]]) for q in queries}
    graph_meta = manifest(scene, graph, dump, bag, views)
    snapshot_meta, arrays = snapshots(scene, views, queries, times)
    vectors = query_features(args, scene, queries)
    gt = yaml.safe_load((args.annotations / "tier1_single" / f"{scene}.yaml").read_text())
    documents = {
        "manifest": graph_meta,
        "snapshots": snapshot_meta,
        "queries": {"scene": scene, "clip_model": CLIP_MODEL, "tier2": queries},
        "timeline": {"query_times": times, "tpf_s_per_frame": tpf},
        "ground_truth": {q["task_text"]: gt[q["task_text"]] for q in queries},
    }
    for name, doc in documents.items():
        (args.out / f"{name}_{scene}.json").write_text(
            json.dumps(doc, indent=2, allow_nan=False) + "\n"
        )
    np.savez(args.out / f"snapshots_{scene}.npz", **arrays)
    np.savez(args.out / f"queries_{scene}.npz", tier2=vectors)
    print(f"[inputs] {scene}: wrote seven files under {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True, help="RG JSONL, graph and bags/")
    parser.add_argument("--annotations", type=Path, required=True, help="JITOMA-Bench annotations/")
    parser.add_argument("--baseline-reports", type=Path, required=True, help="Capture reports root")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=SCENES)
    parser.add_argument("--device", default="cpu", help="CLIP device, e.g. cuda:0")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--clip-pretrained", type=Path, help="Local ViT-H-14 checkpoint")
    source.add_argument("--query-cache", type=Path, help="Directory of saved queries_*.json/.npz pairs")
    args = parser.parse_args()
    if args.query_cache and args.query_cache.resolve() == args.out.resolve():
        parser.error("Keep the query cache separate from the output directory")
    args.out.mkdir(parents=True, exist_ok=True)
    for scene in args.scenes:
        rebuild(args, scene)


if __name__ == "__main__":
    main()
