# ConceptGraphs · Experiment 1

[Experiment 1](../README.md) · [Chinese](README.zh-CN.md) · [Upstream ConceptGraphs](https://github.com/concept-graphs/concept-graphs)

From the repository root, with Python 3.10+:

```bash
python -m pip install .
python -m experiments.exp1.cg --download
```

This caches [porter-exp1-cg-v1.zip](https://github.com/porter-3dsg/porter-3dsg/releases/download/v1.2/porter-exp1-cg-v1.zip) in `data/`. Omit `--download` to reuse it, or pass `--archive PATH`. See `results/exp1/cg/g10/` for `table.md` and per-event IDs, bytes, losses and IoUs in `events.json`.

**CPU replay.** Recompute 35 residency decisions and rank both methods' query candidates from captured CLIP features and 3D boxes. The check uses the [released run](expected_results.json), not the printed Table 1 values. Final and Peak come from mapping logs; the replay does not time mapping or transfers.

- **CG + PORTER.** Map resident objects, answer any previous task due on this frame, then schedule the new task over all known anchors (top-5 support, threshold 0.2, loss limit 0.10). Grounding ranks all resident objects by similarity to the full task. New objects start local. Changing the policy requires remapping.
- **Vanilla.** Use archived query snapshots with at least three detections per object. The merge interval is 100 frames in Apartment and Office and 20 in Cubicle; CG + PORTER uses 20 throughout.

The [packer](inputs.py) deduplicates feature vectors losslessly. The archive contains no images, point clouds, rankings or target plans. Per-object byte counts from the unfiltered Vanilla end map provide a separate size reference, not a measured peak.
