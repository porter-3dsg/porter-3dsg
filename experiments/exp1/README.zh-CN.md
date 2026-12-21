# 实验 1 · 跨建图系统的驻留管理（表 1）

[返回实验 1](../../README.zh-CN.md#实验-1跨建图系统的驻留管理表-1) · [English](README.md)

在不同的三维场景图建图系统中，PORTER 能否在保持物体定位能力的同时，减少机器人本地驻留的载荷数量？

**实验设置。** 在 [JITOMA-Bench](https://github.com/CYandYue/JITOMA_Bench) 的 Apartment、Office 和 Cubicle 三个场景中依次执行共 35 个 Tier 2 任务，场景内切换任务时不重置记忆。对 [ConceptGraphs](https://github.com/concept-graphs/concept-graphs)、[ReasoningGraph](https://github.com/ntnu-arl/reasoning_hydra)、[Clio](https://github.com/MIT-SPARK/Clio) 和 [DAAAM](https://github.com/MIT-SPARK/DAAAM) 分别进行配对比较，接入 PORTER 前后使用相同的输入、任务顺序与建图参数。

**驻留策略。** 每次切换任务时，PORTER 根据预先确定的任务需求，决定保留、卸载或拉回哪些载荷。卸载后物体的锚点仍留在本地，载荷在拉回前暂停更新。真值框仅用于评测。

**评估指标。** 定位精度报告首个检索结果的 3D IoU，以及在 IoU 阈值 0.1、0.2、0.3 上取平均的 mRecall@1 和 mRecall@3。Objs 和 Peak 分别表示本地驻留载荷数量的均值和峰值，TPF 表示平均每帧建图耗时。

[![表 1：四种建图系统接入 PORTER 前后的定位精度与效率](../../assets/table1.png)](../../assets/table1.png)

以 Office 场景为例，接入 PORTER 后，ConceptGraphs 的平均驻留载荷数从 924 降至 128，mRecall@3 保持在 45.2%。

**开放进度。** 当前目录仅提供实验说明，四种建图系统的完整复现流程尚在整理中。可直接运行的实验见[实验 2](../exp2/README.zh-CN.md)。
