# ConceptGraphs · Reproducing Fig. 2

[Back to Experiment 2](../README.md) · [Chinese](README.zh-CN.md)

Compare five policies on 25 tasks across three frozen ConceptGraphs maps. The experiment recomputes rankings, retrieval, 3D overlap and recall from features. It needs neither RGB-D reconstruction nor the paper’s result files.

**1. Download and run.** Install the [Experiment 2 dependencies](../../../README.md#setup), then run from the repository root:

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments.exp2.cg --download
```

The command caches [`porter-fig2-v1.zip`](https://github.com/porter-3dsg/porter-3dsg/releases/download/v1.0/porter-fig2-v1.zip) (6.1 MiB) and three JITOMA-Bench annotation files under `data/`. To rerun offline, use `python -m experiments.exp2.cg`.

For the published maps, run `python -m experiments.exp2.cg.verify` to check per-step offloading ratios and recall, all five curves and their nAUCs.

**2. View the results.** Open `fig2.pdf` or `fig2.png` in `results/exp2/`. The columns below show **relative mRecall@3 (% of Keep-All)** at matched percentages of payload bytes offloaded. A value of 100 means matching Keep-All, not perfect recall.

| Policy | 50% | 60% | 75% | 85% | 95% | nAUC (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 62.95 | 55.41 | 42.95 | 18.69 | 4.26 | 57.46 |
| Largest-First | 86.89 | 86.89 | 45.90 | 36.07 | 14.75 | 72.98 |
| CLIP/Byte | 86.89 | 86.89 | 55.74 | 32.79 | 19.67 | 76.55 |
| Requirement/Byte | 90.16 | 86.89 | 78.69 | 36.07 | 24.59 | 80.74 |
| **PORTER** | **100.00** | **100.00** | **100.00** | **100.00** | **85.25** | **98.30** |

## Manual download or offline setup

1. Open [Release v1.0](https://github.com/porter-3dsg/porter-3dsg/releases/tag/v1.0) → **Assets** and download **`porter-fig2-v1.zip`**. GitHub’s two **Source code** archives contain the repository at tag `v1.0`, not the maps. Save the map archive as `data/porter-fig2-v1.zip` without extracting it, or specify its path with `--archive`.
2. If only the annotations are missing, run `python -m experiments.exp2.cg --download-annotations`. This never downloads the ZIP.
3. For a fully offline run, also copy the [three YAML files](https://github.com/CYandYue/JITOMA_Bench/tree/main/annotations/tier3_complex) to `data/JITOMA_Bench/annotations/tier3_complex/`: `apartment.yaml`, `cubicle.yaml` and `office.yaml`. Run `python -m experiments.exp2.cg` with no download flag, or point `--benchmark /path/to/JITOMA_Bench` at your own benchmark root.

## Outputs

Results go to `results/exp2/` by default. Use `--output DIR` to keep separate runs.

| File | Contents |
| --- | --- |
| `fig2.pdf`, `fig2.png` | Paper waterfall plot |
| `steps.csv` | Each task, policy and step, including removed object ID, cumulative bytes and absolute mRecall@3 |
| `curves.csv` | Relative mRecall@3 (%) at 5,001 matched byte targets; Random sample standard deviation |
| `summary.csv` | Five highlighted ratios and exact normalized area under the curve (nAUC) |

## Evaluation protocol

- **Inputs:** frozen stride-1, seed-0 maps of Apartment (429 objects, 8 tasks),
  Cubicle (229, 11) and Office (922, 6). Each task starts with all payloads
  resident. We use oracle requirement labels, not GT boxes, for ranking.
- **Policies:** Random uses five seeds (0–4) derived per task. Largest-First
  removes the biggest payload. CLIP/Byte scores the whole instruction;
  Requirement/Byte uses a dense weighted mean of requirement features.
  Both remove low scores per byte first. PORTER uses top-5 support per
  requirement, similarity threshold 0.2, anchor support 0, and ISE floor
  1e-6. Its dynamic trace gives the eviction order, not the sorted transfer list.
- **Metric:** after each whole-object eviction, search only resident payloads.
  Match the top three results per query to required GT groups; average recall
  over 3D IoU thresholds 0.1, 0.2 and 0.3. Extents are full lengths. Use
  the first state reaching each byte target, without interpolation. Divide
  the mean across 25 tasks by the Keep-All mean (0.13555556), then average
  the Random runs. Compute area on the actual byte breakpoints, not the plot grid.

## Rebuilding the maps

**Skip this section if you use the published maps.**

1. **Build and export externally.** Run [ConceptGraphs](https://github.com/concept-graphs/concept-graphs) on Apartment, Cubicle and Office (stride 1, seed 0). Convert each scene’s native output to `manifest.json` and `catalog.npz` under `<maps>/<scene>_stride1_seed0/` (lowercase scene names). See [prepare.py](prepare.py#L46-L76) for the required fields.
2. **Package and evaluate.** The first command adds text features and creates a new ZIP. It requires `torch==2.8.0`, `torchvision==0.23.0` and `open_clip_torch==2.20.0`. The second runs the Fig. 2 experiment on that ZIP.

```bash
python -m experiments.exp2.cg.prepare --maps /path/to/maps \
    --benchmark /path/to/JITOMA_Bench --output data/my-maps.zip
python -m experiments.exp2.cg --archive data/my-maps.zip \
    --benchmark /path/to/JITOMA_Bench --output results/my-maps
```

Use `--archive` instead of `--download` for your own maps. Results may differ from the paper.

Please follow the terms of [JITOMA-Bench](https://github.com/CYandYue/JITOMA_Bench),
[Clio](https://github.com/MIT-SPARK/Clio), [ConceptGraphs](https://github.com/concept-graphs/concept-graphs)
and [OpenCLIP](https://github.com/mlfoundations/open_clip) when using their resources.
