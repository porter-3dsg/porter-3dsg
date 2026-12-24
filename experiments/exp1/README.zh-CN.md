# 实验 1 · 跨建图系统的驻留管理（表 1）

[返回实验 1](../../README.zh-CN.md#实验-1跨建图系统的驻留管理表-1) · [English](README.md)

在不同的三维场景图建图系统中，PORTER 能否在保持物体定位能力的同时，减少机器人本地驻留的载荷数量？

**实验设置。** 在 [JITOMA-Bench](https://github.com/CYandYue/JITOMA_Bench) 的 Apartment、Office 和 Cubicle 三个场景中依次评估共 35 个 Tier 2 任务。对 [ConceptGraphs](https://github.com/concept-graphs/concept-graphs)、[ReasoningGraph](https://github.com/ntnu-arl/reasoning_hydra)、[Clio](https://github.com/MIT-SPARK/Clio) 和 [DAAAM](https://github.com/MIT-SPARK/DAAAM) 分别进行配对比较，接入 PORTER 前后使用相同的输入、任务顺序与建图参数。

**驻留策略。** PORTER 根据任务需求选择本地驻留的载荷。载荷卸载后，物体锚点仍留在本地供后续规划使用。真值框仅用于评测。

**评估指标。** 定位精度报告首个检索结果的 3D IoU，以及在 IoU 阈值 0.1、0.2、0.3 上取平均的 mRecall@1 和 mRecall@3。Objs 和 Peak 分别表示本地驻留载荷数量的均值和峰值，TPF 表示平均每帧建图耗时。

[![表 1：四种建图系统接入 PORTER 前后的定位精度与效率](../../assets/table1.png)](../../assets/table1.png)

以 Office 场景为例，接入 PORTER 后，ConceptGraphs 的平均驻留载荷数从 924 降至 128，mRecall@3 保持在 45.2%。

## 复现 ReasoningGraph 的两行结果

在仓库根目录使用 Python 3.10+ 和 NumPy，也可复用[实验 2 的环境](../../README.zh-CN.md#环境配置)。回放只需 CPU，无需 ROS 或模型权重。

```bash
python -m pip install .
python -m experiments.exp1.rg --download
```

命令会下载 [`porter-exp1-rg-v1.zip`](https://github.com/porter-3dsg/porter-3dsg/releases/download/v1.1/porter-exp1-rg-v1.zip)（30.7 MiB），核验表 1 中三个场景的 Vanilla 和 +PORTER 结果。输出位于 `results/exp1/rg/g10/table.md`。

**回放口径。** 每次查询的快照包含截至该帧的观测。PORTER 从全部载荷均在本地的状态出发，在 10% 信息损失上限下独立规划，不继承上一次查询的驻留决策，也不模拟在线传输。Objs 为查询时的平均驻留数量，Peak 根据查询间新增的物体数量离线估计。两行共用原始建图时实测的 TPF。

[ReasoningGraph 回放细节与从 RGB-D 开始的完整流程 →](rg/README.zh-CN.md)

表 1 中 ConceptGraphs、Clio 和 DAAAM 的复现代码尚未发布。
