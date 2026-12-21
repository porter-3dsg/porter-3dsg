# Experiment 1 · Construction-Agnostic Residency (Table 1)

[Back to Experiment 1](../../README.md#experiment-1-construction-agnostic-residency-table-1) · [Chinese](README.zh-CN.md)

Can PORTER reduce the number of payloads a robot keeps locally while preserving object grounding across different 3D scene graph builders?

**Protocol.** We run 35 sequential [JITOMA-Bench](https://github.com/CYandYue/JITOMA_Bench) Tier 2 tasks across Apartment, Office and Cubicle. Within each scene, memory persists across tasks. We compare [ConceptGraphs](https://github.com/concept-graphs/concept-graphs), [ReasoningGraph](https://github.com/ntnu-arl/reasoning_hydra), [Clio](https://github.com/MIT-SPARK/Clio) and [DAAAM](https://github.com/MIT-SPARK/DAAAM) with and without PORTER, using the same inputs, task sequence and builder settings for each pair.

**Residency.** At each task switch, PORTER uses the task’s fixed requirements to decide which payloads to keep, offload or retrieve. Offloaded objects retain local anchors, but their payloads remain frozen until retrieved. Ground-truth boxes are used only for evaluation.

**Metrics.** We report top-1 3D IoU, mRecall@1 and mRecall@3. Each mRecall averages recall over IoU thresholds 0.1, 0.2 and 0.3. Objs and Peak are the mean and maximum numbers of locally resident payloads; TPF is the mean mapping time per frame.

[![Table 1: Grounding and efficiency with and without PORTER](../../assets/table1.png)](../../assets/table1.png)

In Office, for example, PORTER reduced the mean number of resident ConceptGraphs payloads from 924 to 128 while mRecall@3 stayed at 45.2%.

**Release status.** This directory documents the protocol only. The four builder-specific reproduction pipelines are not yet included. For a runnable experiment, see [Experiment 2](../exp2/README.md).
