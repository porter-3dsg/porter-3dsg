"""Replay the decision and grounding stages of a fixed ConceptGraphs trajectory."""

import numpy as np
import porter as pt

from . import LOSS_LIMIT, SCENES, SPACE
from .inputs import snapshot
from .native import ordered_events


def plan_switch(sample, offloaded, constraints):
    """Carry offloaded IDs across switches. New CG objects start resident."""
    ids = sample["ids"]
    catalog = pt.ObjectCatalog(
        object_ids=tuple(ids.tolist()), embeddings=sample["features"],
        payload_nbytes=sample["sizes"], embedding_space=SPACE,
    )
    local = set(catalog.object_ids) - offloaded
    if set(ids[~sample["local"]]) != offloaded:
        raise ValueError("Prior plan differs from the captured CG trajectory; remap to change policy.")
    state = pt.ResidencyState(frozenset(local), frozenset(ids[sample["remote"]].tolist()))
    requirements = tuple(
        pt.Requirement(f"r{i}", text, weight) for i, (text, weight) in enumerate(
            zip(sample["phrases"], sample["weights"], strict=True), start=1)
    )
    plan = pt.plan_requirements(
        catalog, state, requirements, sample["requirement_features"],
        embedding_space=SPACE, constraints=constraints,
        support_config=pt.SupportConfig(top_k_per_requirement=5, similarity_threshold=0.2),
    )
    limit = constraints.max_information_loss_fraction
    if not plan.feasible or (limit is not None and plan.information_loss_fraction > limit + 1e-9):
        raise ValueError(f"Invalid plan for {sample['text']}: {plan.reason}")
    total = catalog.total_payload_nbytes
    return {
        "requirements": sample["phrases"].tolist(),
        "target_local_ids": list(plan.target_local_ids),
        "push_ids": list(plan.push_ids), "pull_ids": list(plan.pull_ids),
        "information_loss_fraction": plan.information_loss_fraction,
        "catalog_bytes": total, "local_bytes": plan.target_payload_bytes,
        "offload_fraction": 1 - plan.target_payload_bytes / total,
    }


def ground(objects, query, gt):
    """Cosine rank first, then evaluate each of the top three against all GT boxes."""
    features = objects["features"].astype(np.float64)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    scores = (features / np.maximum(norms, 1e-12)) @ query
    top = np.argsort(-scores, kind="stable")[:3]
    boxes = objects["boxes"][top]
    lower = np.maximum(boxes[:, None, 0], gt[:, 0])
    upper = np.minimum(boxes[:, None, 1], gt[:, 1])
    intersection = np.maximum(upper - lower, 0).prod(axis=-1)
    volumes = (boxes[:, 1] - boxes[:, 0]).prod(axis=-1)
    union = volumes[:, None] + (gt[:, 1] - gt[:, 0]).prod(axis=-1) - intersection
    ious = (intersection / np.maximum(union, 1e-8)).max(axis=1)
    return {"count": len(features), "top3_ids": objects["ids"][top].tolist(),
            "scores": scores[top].tolist(), "ious": ious.tolist()}


def summarize(scene, method, queries, final, peak):
    hits = [q[method]["ious"] for q in queries]
    thresholds = np.array([0.1, 0.2, 0.3])
    row = {"scene": scene, "method": method, "n_queries": len(hits),
           "iou_top1": float(np.mean([(x or [0])[0] for x in hits])),
           "objs": int(final), "peak": int(peak)}
    for k in (1, 3):
        best = np.array([max(x[:k], default=0) for x in hits])
        row[f"mR@{k}"] = float(np.mean(best[:, None] >= thresholds))
    return row


def replay(data, scene):
    frames, n = SCENES[scene]
    if (len(data["frames"]) != frames or int(data["peak"]) < max(data["frames"])
            or len(set(data["query"])) != n or len(set(data["switch"])) != n):
        raise ValueError(f"Incomplete capture: {scene}")
    paired = "vanilla" in data
    if paired and not np.array_equal(data["vanilla"], data["query"]):
        raise ValueError("Vanilla and PORTER query frames differ")
    budget = data.get("budget_bytes")
    constraints = (pt.ScheduleConstraints(max_information_loss_fraction=LOSS_LIMIT)
                   if budget is None else pt.ScheduleConstraints(budget_bytes=int(budget)))
    timeline = {}
    for kind in ("switch", "query"):
        for frame in data[kind].tolist():
            task = str(data[f"{kind}_{frame}.text"])
            event = {"task_id": task, "type": "inject" if kind == "switch" else "query"}
            timeline.setdefault(frame, []).append(event)

    offloaded, pending = set(), set()
    plans, queries = [], []
    for frame in sorted(timeline):
        for event in ordered_events(timeline[frame]):
            task = event["task_id"]
            if event["type"] == "inject":
                sample = snapshot(data, "switch", frame)
                plan = plan_switch(sample, offloaded, constraints)
                offloaded.update(plan["push_ids"])
                offloaded.difference_update(plan["pull_ids"])
                plans.append(dict(frame=frame, task=task, **plan))
                pending.add(task)
                continue
            if task not in pending:
                raise ValueError(f"{task}: no matching task start")
            pending.remove(task)
            sample = snapshot(data, "query", frame)
            if offloaded.intersection(sample["ids"]):
                raise ValueError(f"{frame}: offloaded payload among local candidates")
            text, gt = sample["query"], sample["gt"]
            result = {"frame": frame, "task": task, "porter": ground(sample, text, gt)}
            if paired:
                vanilla = snapshot(data, "vanilla", frame)
                if str(vanilla["text"]) != task:
                    raise ValueError(f"Vanilla query mismatch at frame {frame}")
                result["vanilla"] = ground(vanilla, text, gt)
            queries.append(result)
    rows = [summarize(scene, "porter", queries, data["final"], data["peak"])]
    if paired:
        rows.insert(0, summarize(scene, "vanilla", queries, data["vanilla_final"], data["vanilla_peak"]))
    return rows, {"switches": plans, "queries": queries}
