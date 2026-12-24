<p align="center">
  <img src="./assets/iclr-2027.svg" alt="ICLR 2027" height="44">
</p>

<h1 align="center">PORTER: Edge–Cloud Residency for<br>Persistent 3D Scene Graph Memory</h1>

<p align="center">
  <a href="https://porter-3dsg.github.io/"><img src="./assets/project-page.svg" alt="HomePage" height="40"></a>
  <a href="https://openreview.net/forum?id=KAHOmLtOMn"><img src="./assets/openreview.svg" alt="OpenReview" height="40"></a>
  <a href="https://arxiv.org/abs/2609.33258"><img src="./assets/arxiv.svg" alt="arXiv" height="40"></a>
  <a href="./README.zh-CN.md"><img src="./assets/zh-cn.svg" alt="Chinese" height="40"></a>
</p>

A robot’s observations grow over time, but its onboard memory is finite. **PORTER** keeps a lightweight anchor for each object in the 3D scene graph. As tasks change, it decides which payloads (point clouds, images) to keep on board and which to offload to the cloud.

<p align="center">
  <a href="./assets/fig3-deployment.jpg"><img src="./assets/fig3-deployment.jpg" width="100%" alt="Mobile robot, four tasks, indoor point-cloud map and camera views at each task boundary"></a>
  <br>
  <em>Fig. 3 · PORTER retrieves nine payloads as the robot revisits the TV and the door in task 4.</em>
</p>

## Updates

- [**PORTER**](https://openreview.net/forum?id=KAHOmLtOMn) has been accepted at **ICLR 2027**.

## Table of Contents

- [Setup](#setup)
- [Core Library](#core-library)
  - [Small Test](#small-test)
- [Experiment](#experiment)
  - [Experiment 1: Construction-Agnostic Residency (Table 1)](#experiment-1-construction-agnostic-residency-table-1)
    - [Quick Reproduction of the ReasoningGraph Rows](#quick-reproduction-of-the-reasoninggraph-rows)
  - [Experiment 2: Residency under Progressive Compression (Fig. 2)](#experiment-2-residency-under-progressive-compression-fig-2)
    - [Quick Reproduction of Fig. 2](#quick-reproduction-of-fig-2)
    - [Rebuild from RGB-D](#rebuild-from-rgb-d)
- [Citation](#citation)

## Setup

Choose one path from the repository root:

1. **Core library.** Run `python -m pip install .` with Python 3.10+. NumPy is the only runtime dependency, including for the [ReasoningGraph replay](#quick-reproduction-of-the-reasoninggraph-rows).
2. **[Small test](#small-test) and [quick Fig. 2 reproduction](#quick-reproduction-of-fig-2).** Use an isolated [Conda environment](environment.yml) for both. The small test alone needs only the core library.

   ```bash
   conda env create -f environment.yml
   conda activate porter-exp2
   export PYTHONNOUSERSITE=1
   python -m pip install --no-build-isolation --no-index '.[exp2,dev]'
   ```

3. **Full experiments.** PORTER is a **construction-agnostic residency layer**. Set up your [3DSG builder](#experiment) and install the core library in a compatible Python 3.10+ environment. Each integration needs an adapter for the builder’s object records and code to apply the residency plan.

## Core Library

A reading corner needs **a seat and a light**. Both the chair and the sofa match “a seat,” but once the sofa is offloaded, the chair is the only option. [PORTER](src/porter/planner.py) repeatedly removes the payload with the lowest **Irreplaceable Support Erasure (ISE) per byte freed**, [re-ranking](src/porter/policies.py) after each removal.

| Inputs & output | Reading corner example |
| --- | --- |
| [Task](src/porter/tasks.py) | “Set up a reading corner” → “a seat” and “a light”. |
| [Objects](src/porter/adapters.py) | Local: chair (1 MB), sofa (2 MB). Remote: lamp (0.5 MB). Each has a CLIP embedding. |
| [Limit](src/porter/types.py) | Keep at most 1.5 MB of payloads, or cap estimated task information loss instead. |
| [Plan](src/porter/reconciliation.py) | **Keep** the chair, **push** the sofa, **pull** the lamp. The application executes the transfers. |

### Small Test

Run this example as-is. Two-dimensional vectors stand in for CLIP features; the task decomposition is fixed.

```python
import numpy as np
import porter as pt

# Example mapper inputs: a seat and a light.
local_objects = {
    "chair": {"clip_embedding": [1, 0],       "payload_nbytes": 1_000_000},
    "sofa":  {"clip_embedding": [0.95, 0.05], "payload_nbytes": 2_000_000},
}
cloud_objects = {
    "lamp":  {"clip_embedding": [0, 1],       "payload_nbytes": 500_000},
}
features = {"a seat": [1, 0], "a light": [0, 1]}


def encode_text(texts):
    return np.array([features[t] for t in texts])


# PORTER only reads the object IDs, embeddings and byte counts.
plan = pt.plan_from_objects(
    "Set up a reading corner.",
    local_objects=local_objects,
    cloud_objects=cloud_objects,
    adapter=pt.DictObjectAdapter(
        clip_key="clip_embedding", payload_nbytes_key="payload_nbytes",
    ),
    embedding_space="toy",
    requirement_provider=pt.CallbackRequirementProvider(
        lambda _: ("a seat", "a light"),
    ),
    text_encoder=pt.CallbackTextEncoder(encode_text, embedding_space="toy"),
    constraints=pt.ScheduleConstraints(budget_bytes=1_500_000),
)
assert plan.feasible
print(plan.target_local_ids)  # ('chair', 'lamp')
print(plan.push_ids)          # ('sofa',)
print(plan.pull_ids)          # ('lamp',)
print(plan.upload_ids)        # ('sofa',)
print(plan.evict_only_ids)    # ()
```

Only pushes without a remote copy need an upload. If the sofa already has a valid copy in `cloud_objects`, it moves from `upload_ids` to `evict_only_ids`. To try a 5% loss limit, replace `budget_bytes=1_500_000` with `max_information_loss_fraction=0.05`.

**Connecting a mapper.** Replace the fixed requirements and toy vectors with your task parser and encoder. The encoder takes a batch of strings and returns one vector per string in the same space as the objects. The [adapter](src/porter/integrations/conceptgraphs.py) can ignore extra fields such as point clouds, observations and storage keys.

**Scaling.** With fixed top-K, feature dimension and requirement count, planning time grows linearly with object count.

## Experiment

[**JITOMA-Bench**](https://github.com/CYandYue/JITOMA_Bench) pairs RGB-D trajectories with task instructions and 3D object annotations in three scenes: Apartment, Office and Cubicle. We use Tier 2 for sequential tasks and Tier 3 for multi-object grounding.

### Experiment 1: Construction-Agnostic Residency (Table 1)

Table 1 compares four builders with and without PORTER on the same trajectories across 35 Tier 2 tasks. We report grounding accuracy, the number of locally resident payloads and time per frame (TPF). [Experiment 1 protocol →](experiments/exp1/README.md)

<p align="center">
  <a href="./assets/table1.png"><img src="./assets/table1.png" width="100%" alt="Table 1: Grounding accuracy and efficiency of four 3DSG builders with and without PORTER across three scenes."></a>
  <br>
  <em>Table 1 · Objs and Peak report the mean and maximum number of locally resident payloads. Anchors stay on the robot after offloading.</em>
</p>

| Upstream builder | Approach |
| --- | --- |
| [ConceptGraphs](https://github.com/concept-graphs/concept-graphs) | Fuses RGB-D observations into open-vocabulary 3D objects. |
| [ReasoningGraph](https://github.com/ntnu-arl/reasoning_hydra) | Models object relationships in a hierarchical scene graph for task reasoning. |
| [Clio](https://github.com/MIT-SPARK/Clio) | Groups object primitives and regions according to the task. |
| [DAAAM](https://github.com/MIT-SPARK/DAAAM) | Tracks and describes objects over time in a dynamic scene graph. |

#### Quick Reproduction of the ReasoningGraph Rows

After [setup](#setup), run this from the repository root to download the [precomputed inputs](https://github.com/porter-3dsg/porter-3dsg/releases/download/v1.1/porter-exp1-rg-v1.zip) (30.7 MiB) and verify both ReasoningGraph rows on CPU:

```bash
python -m experiments.exp1.rg --download
```

See `results/exp1/rg/g10/table.md`. PORTER plans independently at each query with a 10% information-loss limit. Peak is estimated offline; both rows use the same recorded mapping TPF. [Replay details and full RGB-D workflow →](experiments/exp1/rg/README.md)

### Experiment 2: Residency under Progressive Compression (Fig. 2)

On 25 Tier 3 tasks, [five policies](experiments/exp2/cg/policies.py) start from the same frozen ConceptGraphs maps. Only the offloading order changes. We measure mRecall@3 relative to Keep-All as the fraction of payload bytes offloaded increases. [Experiment 2 protocol →](experiments/exp2/README.md)

<p align="center">
  <a href="./assets/fig2.png"><img src="./assets/fig2.png" width="100%" alt="Figure 2: Relative mRecall@3 versus payload bytes offloaded for PORTER and four baselines."></a>
  <br>
  <em>Fig. 2 · After offloading 95% of payload bytes, PORTER retains 85.25% of Keep-All mRecall@3.</em>
</p>

#### Quick Reproduction of Fig. 2

Skip mapping with [`porter-fig2-v1.zip`](https://github.com/porter-3dsg/porter-3dsg/releases/download/v1.0/porter-fig2-v1.zip) (6.1 MiB). Each scene has one compressed NumPy `.npz` with object IDs, object and text embeddings, predicted 3D boxes and payload byte counts. After [setup](#setup), run the following to download the maps and annotations and reproduce Fig. 2:

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments.exp2.cg --download
```

Find `fig2.pdf`, `fig2.png` and the CSVs in `results/exp2/`. [Offline setup, evaluation protocol and results →](experiments/exp2/cg/README.md)

#### Rebuild from RGB-D

Optional: run [ConceptGraphs](https://github.com/concept-graphs/concept-graphs) on JITOMA-Bench and convert its output outside this repository. PORTER then [packages and evaluates the maps](experiments/exp2/cg/README.md#rebuilding-the-maps).

## Citation

```bibtex
@article{chang2026porter,
  title={PORTER: Edge-Cloud Residency for Persistent 3D Scene Graph Memory},
  author={Chang, Yue and Tian, Yifan and Peng, Jiajing and Huang, Dazhi and Chen, Rufeng and Zhang, Zhaofan and Chen, Li and Xie, Sihong},
  journal={arXiv preprint arXiv:2609.33258},
  year={2026}
}
```
