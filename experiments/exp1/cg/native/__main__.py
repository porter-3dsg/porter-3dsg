"""Rebuild one stateful Tier 2 CG + PORTER run from RGB-D and CG detections."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import numpy as np

import porter as pt
from porter.integrations.conceptgraphs import ConceptGraphResidencyStore
from experiments.exp2.cg.geometry import Box3D

from .. import LOSS_LIMIT, SCENES, SPACE
from ..capture import Recorder
from . import ordered_events
from .mapping import cache_dir, detections, finalize, map_frame, mapping_config


def annotations(root, scene, n_frames):
    import yaml

    timeline = yaml.safe_load((root / "tier2_multi" / f"{scene}.yaml").read_text())
    boxes = yaml.safe_load((root / "tier1_single" / f"{scene}.yaml").read_text())
    phrases = json.loads(Path(__file__).with_name("requirements.json").read_text())
    events = defaultdict(list)
    gt = {}
    for event in timeline["events"]:
        frame, text = event["frame"], event["task_text"]
        if not 0 <= frame < n_frames or text not in phrases or not boxes.get(text):
            raise ValueError(f"Invalid {scene} event: {event}")
        if any(e["type"] == event["type"] for e in events[frame]):
            raise ValueError(f"Duplicate {event['type']} at frame {frame}")
        events[frame].append(event)
        gt[text] = [Box3D.from_mapping(b).aabb_bounds() for b in boxes[text]]
    return {f: ordered_events(rows) for f, rows in events.items()}, phrases, gt


def text_encoder(device):
    import open_clip
    import torch

    model, _, _ = open_clip.create_model_and_transforms("ViT-H-14", "laion2b_s32b_b79k")
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer("ViT-H-14")

    @torch.no_grad()
    def encode(text):
        features = model.encode_text(tokenizer([text]).to(device))
        return torch.nn.functional.normalize(features, dim=-1).cpu().numpy().astype(np.float32)

    return encode


def switch(store, recorder, frame, task, phrase, features, constraints):
    prepared = store.prepare_scene()
    requirements = (pt.Requirement("r1", phrase),)
    recorder.switch(frame, task, requirements, features, prepared)
    plan = pt.plan_requirements(
        prepared.catalog, prepared.state, requirements, features,
        embedding_space=SPACE, constraints=constraints,
        support_config=pt.SupportConfig(top_k_per_requirement=5, similarity_threshold=0.2),
    )
    if not plan.feasible:
        raise RuntimeError(f"Frame {frame}: {plan.reason}")
    store.apply_plan(plan, frame_idx=frame)
    return {
        "frame": frame, "task": task, "loss": plan.information_loss_fraction,
        "catalog_bytes": prepared.catalog.total_payload_nbytes,
        "local_bytes": plan.target_payload_bytes, "local_objects": len(plan.target_local_ids),
        "pushes": len(plan.push_ids), "pulls": len(plan.pull_ids),
    }


def run(args):
    import torch

    root = args.benchmark.resolve() / "scenes" / args.scene
    cache = cache_dir(args.artifact_root, args.scene)
    poses = np.loadtxt(root / "traj_odom.txt", dtype=np.float32).reshape(-1, 4, 4)
    events, phrases, gt = annotations(args.benchmark / "annotations", args.scene, len(poses))
    if (len(poses), len(gt)) != SCENES[args.scene]:
        raise ValueError(f"Unexpected trajectory or task count for {args.scene}")
    if args.budget_bytes is None:
        constraints = pt.ScheduleConstraints(max_information_loss_fraction=LOSS_LIMIT)
    else:
        constraints = pt.ScheduleConstraints(budget_bytes=args.budget_bytes)
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = mapping_config(args.device)
    store = ConceptGraphResidencyStore(embedding_space=SPACE)
    recorder = Recorder(args.output, args.scene)
    encode = None
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    counts, switches = [], []
    peak_bytes = 0
    for frame, pose in enumerate(poses):
        foreground = detections(cfg, root, cache, frame, pose)
        map_frame(store, cfg, frame, foreground)
        stats = store.residency_stats(include_payload_bytes=args.calibrate_peak)
        counts.append(stats["local_object_count"])
        if args.calibrate_peak:
            # All objects stay live. Sample after each frame's periodic operations.
            peak_bytes = max(peak_bytes, stats["local_payload_bytes"])
            continue
        for event in events.get(frame, ()):
            if encode is None:
                encode = text_encoder(args.device)
            text = event["task_text"]
            if event["type"] == "query":
                recorder.query(frame, text, encode(text)[0], store.local_items(), gt[text])
            else:
                phrase = phrases[text]
                switches.append(switch(store, recorder, frame, text, phrase, encode(phrase), constraints))

    finalize(store, cfg, len(poses) - 1)
    stats = store.residency_stats(include_payload_bytes=args.calibrate_peak)
    final, peak = stats["local_object_count"], stats["peak_local_object_count"]
    summary = {"scene": args.scene, "frames": len(poses), "final": final, "peak": peak}
    if args.calibrate_peak:
        peak_bytes = max(peak_bytes, stats["local_payload_bytes"])
        summary.update(keep_all_peak_bytes=peak_bytes, budget_bytes=peak_bytes // 100)
        print(f"Keep-All peak: {peak_bytes} bytes. Rerun with --budget-bytes {peak_bytes // 100}")
    else:
        recorder.finish(counts, final, peak)
        summary.update(budget_bytes=args.budget_bytes, switches=switches,
                       max_information_loss_fraction=constraints.max_information_loss_fraction)
    (args.output / "capture.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{args.scene}: final={final}, peak={peak}. See {args.output / 'capture.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--scene", choices=SCENES, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New single-scene directory")
    parser.add_argument("--device", default="cuda")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--budget-bytes", type=int, help="Replace the 0.10 loss bound with a byte cap")
    mode.add_argument("--calibrate-peak", action="store_true", help="Measure the Keep-All peak only")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
