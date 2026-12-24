# ReasoningGraph · Table 1

[Experiment 1](../README.md) · [Chinese](README.zh-CN.md) · [Upstream ReasoningGraph](https://github.com/ntnu-arl/reasoning_hydra)

## Quick verification on CPU

Run from the **repository root** with Python 3.10+. The replay needs only PORTER and NumPy. You can reuse the [Experiment 2 environment](../../../README.md#setup).

```bash
python -m pip install .
python -m experiments.exp1.rg --download
```

This caches [porter-exp1-rg-v1.zip](https://github.com/porter-3dsg/porter-3dsg/releases/download/v1.1/porter-exp1-rg-v1.zip) (30.7 MiB) in `data/`. It contains the 35 query snapshots, object and text features, predicted and annotated boxes, payload byte counts, observation timestamps and the original mapping timings. No RGB-D, checkpoints, preselected objects or grounding scores are needed.

Expect three `PASS` lines and this table in `results/exp1/rg/g10/table.md`. The [reference values](expected_results.json) are checked **after** planning and scoring. See `table.json` for unrounded metrics and `queries.json` for the selected IDs, bytes, losses, rankings and IoUs.

| Scene | Method | IoU (%) | mR@1 (%) | mR@3 (%) | Objs | Peak | TPF (s/frame) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Apartment | Vanilla | 12.6 | 33.3 | 33.3 | 276 | 488 | 2.91 |
| Apartment | + PORTER | 12.6 | 33.3 | 33.3 | 5 | 92 | 2.91 |
| Office | Vanilla | 17.3 | 42.9 | 45.2 | 261 | 605 | 3.05 |
| Office | + PORTER | 17.3 | 42.9 | 45.2 | 4 | 83 | 3.05 |
| Cubicle | Vanilla | 12.9 | 22.2 | 29.6 | 149 | 260 | 2.92 |
| Cubicle | + PORTER | 12.9 | 22.2 | 29.6 | 4 | 59 | 2.92 |

**Offline.** Omit `--download` to reuse the cached ZIP, or use `--archive /path/to/porter-exp1-rg-v1.zip` without extracting it. Use `--scenes cubicle --output results/rg-cubicle` for one scene. To verify the 5% setting separately, run `python -m experiments.exp1.rg --guard-fraction 0.05` (output: `g05/`).

## What the replay measures

- **Planning.** Each query uses detections through that frame only. Objects are clustered independently for each prefix, so IDs are local to a snapshot. Vanilla keeps all objects. [PORTER](replay.py) starts from the same all-local set with a **10% information-loss limit**, no byte cap, and one cleaned query phrase as the requirement (top-5 support, threshold 0.2). Each retained mask pixel with valid depth counts as 12 bytes of XYZ. This is an offline residency comparison, not a stateful transfer or RAM benchmark.
- **Grounding.** Rank resident objects by cosine similarity between mask and text features (OpenCLIP ViT-H-14). Match the top three against Tier 1 boxes for the task using [oriented-box IoU](geometry.py) (full side lengths, 200,000 samples, seed 0). IoU is the mean top-1 overlap. mR@k averages hits at 0.1, 0.2 and 0.3.
- **Efficiency.** Objs averages the resident count at queries. Peak estimates arrivals between queries from the fifth kept observation of each full-scene object (last if fewer remain), including the start and end of the sequence. Both rows use the same measured Vanilla capture TPF; it excludes offline clustering, planning and transfers.

## Optional: rebuild from RGB-D

1. Follow the [capture guide](capture/README.md) in a separate ROS Noetic environment. The evaluation object layer comes from the YOLOE/CLIP detection dump; the Hydra backend provides frame acknowledgements for timing.
2. In that environment, keep the paths from the guide and generate seven input files per scene. Full-scene boxes use scale 1.3 for the manifest; query boxes are unscaled. You can substitute `--query-cache /path/to/unpacked-zip` for `--clip-pretrained "$CLIP"` when reusing the original text embeddings.

```bash
python experiments/exp1/rg/prepare/rebuild.py \
  --artifacts "$ARTIFACTS" --annotations "$JITOMA/annotations" \
  --baseline-reports "$REPORTS" --clip-pretrained "$CLIP" \
  --device cuda:0 --out data/rg-rebuilt
```

3. Return to the Python 3.10+ environment above. New detections and timings can differ, so this mode checks query counts and loss bounds, not equality to the archived scores.

```bash
python -m experiments.exp1.rg --input-dir data/rg-rebuilt --new-capture
```

Please follow the terms of [JITOMA-Bench](https://github.com/CYandYue/JITOMA_Bench), [Clio](https://github.com/MIT-SPARK/Clio), [OpenCLIP](https://github.com/mlfoundations/open_clip) and the [capture dependencies](capture/THIRD_PARTY_NOTICES.txt).
