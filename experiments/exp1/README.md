# Experiment 1 · Construction-Agnostic Residency (Table 1)

[Back to Experiment 1](../../README.md#experiment-1-construction-agnostic-residency-table-1) · [Chinese](README.zh-CN.md)

We evaluate 35 [JITOMA-Bench](https://github.com/CYandYue/JITOMA_Bench) Tier 2 tasks across Apartment, Office and Cubicle. We report top-1 3D IoU and mRecall@1/3 averaged over IoU thresholds 0.1, 0.2 and 0.3. Object counts exclude offloaded payloads and their local anchors.

[![Table 1: Grounding and efficiency with and without PORTER](../../assets/table1.png)](../../assets/table1.png)

## CPU replay

From the repository root, use Python 3.10+ and run either replay:

```bash
python -m pip install .
python -m experiments.exp1.cg --download
python -m experiments.exp1.rg --download
```

| Builder | Planning | Results |
| --- | --- | --- |
| [ConceptGraphs](cg/README.md) | At each task switch, carrying residency across tasks | `results/exp1/cg/g10/table.md` |
| [ReasoningGraph](rg/README.md) | Independently at each query | `results/exp1/rg/g10/table.md` |

**Residency constraint.** Both replays use `max_information_loss_fraction=0.10` without a byte cap. This avoids a separate Keep-All calibration for each scene and payload format. In CG, the mean fraction of known payload bytes offloaded immediately after a switch was **99.50%** (35 switches).

For a 99% offloading target relative to the Keep-All peak, [calibrate CG](cg/native/__main__.py) with `--calibrate-peak`, then rerun with `--budget-bytes B` where `B = peak_payload_bytes // 100`. New observations can increase residency between switches.
