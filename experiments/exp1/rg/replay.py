"""Independent query-time plans, resident-only retrieval and estimated peak."""

from functools import lru_cache

import numpy as np
import porter as pt

from .geometry import obb_iou, quat_to_matrix
from .inputs import load_scene


SPACE = "open_clip:ViT-H-14:laion2B-s32B-b79K"
THRESHOLDS = (0.1, 0.2, 0.3)


def select(snapshot, text, vector, guard):
    """Recreate the all-local prefix. IDs have no meaning across prefixes."""
    catalog = pt.ObjectCatalog(
        object_ids=tuple(snapshot["ids"].tolist()),
        embeddings=snapshot["feats"],
        payload_nbytes=snapshot["payload"],
        embedding_space=SPACE,
    )
    state = pt.ResidencyState(local_ids=frozenset(catalog.object_ids), remote_ids=frozenset())
    task = pt.prepare_task(
        catalog, (pt.Requirement(id="r0", text=text, weight=1.0),),
        vector[None, :].astype(np.float32), embedding_space=SPACE,
        config=pt.SupportConfig(similarity_threshold=0.2, top_k_per_requirement=5,
                                anchor_support_scale=0.0),
    )
    plan = pt.PorterPlanner().plan_prepared(
        catalog, state, task, pt.ScheduleConstraints(max_information_loss_fraction=guard)
    )
    if not plan.feasible or not 0 <= plan.information_loss_fraction <= guard + 1e-9:
        raise ValueError(f"{text}: infeasible plan or loss limit exceeded")
    return plan


def evaluate_query(snapshot, query, vector, gt, guard):
    n = len(snapshot["ids"])
    result = {
        "query_id": query["query_id"], "frame": query["frame"], "task": query["task_text"],
        "n_snapshot": n, "snapshot_full_bytes": int(snapshot["payload"].sum()),
    }
    if not n:  # A fresh capture can have no confirmed objects at an early query.
        empty = dict(n_target=0, target_payload_bytes=0, information_loss_fraction=0.0,
                     top3_ids=[], iou1=0.0, iou3=0.0)
        return dict(result, vanilla=empty, porter=dict(empty, target_local_ids=[]))

    plan = select(snapshot, query["query_text"], vector, guard)
    positions = {int(obj): i for i, obj in enumerate(snapshot["ids"])}
    local = np.asarray([positions[obj] for obj in plan.target_local_ids], dtype=np.int64)
    if int(snapshot["payload"][local].sum()) != plan.target_payload_bytes:
        raise ValueError("Target payload size does not match the selected IDs")
    features = snapshot["feats"].astype(np.float64)
    features /= np.linalg.norm(features, axis=1, keepdims=True)

    @lru_cache(maxsize=None)
    def overlap(i):
        return max(obb_iou(
            snapshot["centers"][i], snapshot["extents"][i], snapshot["axes"][i],
            box["center"], box["extents"], quat_to_matrix(**box["rotation"]),
        ) for box in gt)

    def score(rows):
        # Use the same text feature for both methods. GT is consulted only after ranking.
        order = np.argsort(-(features[rows] @ vector))[:3]
        best = rows[order]
        ious = [overlap(i) for i in best]
        return {
            "n_target": len(rows), "top3_ids": snapshot["ids"][best].tolist(),
            "iou1": ious[0] if ious else 0.0, "iou3": max(ious, default=0.0),
        }

    result["vanilla"] = score(np.arange(n))
    result["porter"] = dict(
        score(local), target_local_ids=list(plan.target_local_ids),
        target_payload_bytes=plan.target_payload_bytes,
        information_loss_fraction=plan.information_loss_fraction,
    )
    return result


def estimate_peak(objects, times, counts):
    """Count arrivals before the first query and in (query, next query], including the tail."""
    if len(times) != len(counts) or not counts or np.any(np.diff(times) < 0):
        raise ValueError("Expected one ordered timestamp per query")
    # min_obs=5 precedes outlier removal. Use the last kept view if fewer than five survive.
    arrivals = sorted(sorted(o["member_ts"])[min(4, len(o["member_ts"]) - 1)] for o in objects)
    seen = np.searchsorted(arrivals, times, side="right")
    growth = np.diff(seen, append=len(arrivals))
    return int(max(seen[0], max(growth + np.asarray(counts))))


def summarize(scene, queries, method, peak, tpf):
    results = [q[method] for q in queries]
    first = np.asarray([r["iou1"] for r in results])
    best = np.asarray([r["iou3"] for r in results])

    def recall(values):
        return float(np.mean([np.mean(values >= tau) for tau in THRESHOLDS]))

    return {
        "scene": scene, "method": "Vanilla" if method == "vanilla" else "+ PORTER",
        "n_queries": len(results), "iou_top1": float(first.mean()),
        "mR@1": recall(first), "mR@3": recall(best),
        "objs": float(np.mean([r["n_target"] for r in results])), "peak": peak, "tpf": tpf,
    }


def replay(source, scene, guard):
    tasks, vectors, meta, arrays, boxes, manifest, timeline = load_scene(source, scene)
    queries = []
    for task, vector in zip(tasks, vectors, strict=True):
        info = meta[task["query_id"]]
        sl = slice(info["start"], info["start"] + info["count"])
        snapshot = {k: v[sl] for k, v in arrays.items()}
        queries.append(evaluate_query(snapshot, task, vector, boxes[task["task_text"]], guard))

    # The full-scene manifest is used for Peak only, never to select or rank objects.
    times = [timeline["query_times"][q["query_id"]] for q in queries]
    counts = [q["porter"]["n_target"] for q in queries]
    peak = estimate_peak(manifest["objects"], times, counts)
    tpf = timeline["tpf_s_per_frame"]
    return [
        summarize(scene, queries, "vanilla", len(manifest["objects"]), tpf),
        summarize(scene, queries, "porter", peak, tpf),
    ], queries
