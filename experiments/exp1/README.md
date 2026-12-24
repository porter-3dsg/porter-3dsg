# Experiment 1 · Construction-Agnostic Residency (Table 1)

[Back to Experiment 1](../../README.md#experiment-1-construction-agnostic-residency-table-1) · [Chinese](README.zh-CN.md)

Can PORTER reduce the number of payloads a robot keeps locally while preserving object grounding across different 3D scene graph builders?

**Protocol.** We evaluate 35 sequential [JITOMA-Bench](https://github.com/CYandYue/JITOMA_Bench) Tier 2 tasks across Apartment, Office and Cubicle. We compare [ConceptGraphs](https://github.com/concept-graphs/concept-graphs), [ReasoningGraph](https://github.com/ntnu-arl/reasoning_hydra), [Clio](https://github.com/MIT-SPARK/Clio) and [DAAAM](https://github.com/MIT-SPARK/DAAAM) with and without PORTER, using the same inputs, task sequence and builder settings for each pair.

**Residency.** PORTER selects local payloads based on task requirements. Offloading a payload leaves its anchor available for planning. Ground-truth boxes are used only for evaluation.

**Metrics.** We report top-1 3D IoU, mRecall@1 and mRecall@3. Each mRecall averages recall over IoU thresholds 0.1, 0.2 and 0.3. Objs and Peak are the mean and maximum numbers of locally resident payloads; TPF is the mean mapping time per frame.

[![Table 1: Grounding and efficiency with and without PORTER](../../assets/table1.png)](../../assets/table1.png)

In Office, for example, PORTER reduced the mean number of resident ConceptGraphs payloads from 924 to 128 while mRecall@3 stayed at 45.2%.

## Reproduce the ReasoningGraph rows

From the repository root, use Python 3.10+ with NumPy. You can also reuse the [Experiment 2 environment](../../README.md#setup). The replay runs on CPU without ROS or model checkpoints.

```bash
python -m pip install .
python -m experiments.exp1.rg --download
```

The command downloads [`porter-exp1-rg-v1.zip`](https://github.com/porter-3dsg/porter-3dsg/releases/download/v1.1/porter-exp1-rg-v1.zip) (30.7 MiB) and checks Vanilla and +PORTER against Table 1 for all three scenes. See `results/exp1/rg/g10/table.md`.

**How to read the replay.** Each snapshot includes observations up to the query frame. PORTER starts from all payloads local and plans independently for that query, with a 10% information-loss limit. The replay does not carry residency decisions across tasks or simulate live transfers. Objs is the mean resident count at query time. Peak is estimated offline from object arrivals between queries. Both rows use the same TPF measured during the original mapping run.

[ReasoningGraph replay and full RGB-D workflow →](rg/README.md)

Reproduction code for ConceptGraphs, Clio and DAAAM in Table 1 is not yet included.
