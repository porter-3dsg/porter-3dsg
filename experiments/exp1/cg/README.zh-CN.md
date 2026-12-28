# ConceptGraphs · 实验 1

[实验 1](../README.zh-CN.md) · [English](README.md) · [ConceptGraphs 上游仓库](https://github.com/concept-graphs/concept-graphs)

在仓库根目录使用 Python 3.10+：

```bash
python -m pip install .
python -m experiments.exp1.cg --download
```

命令会将 [porter-exp1-cg-v1.zip](https://github.com/porter-3dsg/porter-3dsg/releases/download/v1.2/porter-exp1-cg-v1.zip) 缓存到 `data/`。离线时省略 `--download`，或指定 `--archive 路径`。结果见 `results/exp1/cg/g10/table.md`，逐次调度的 ID、字节数、损失和查询 IoU 见同目录的 `events.json`。

**CPU 回放。** 根据建图时记录的 CLIP 特征和三维框，重新计算 35 次调度和两组查询的候选排序。核验基准是[本次发布的运行结果](expected_results.json)，不是论文表 1 的印刷数值。Final 和 Peak 来自建图记录，回放不测建图或传输耗时。

- **CG + PORTER。** 对本地驻留物体建图。同帧先回答上一个任务的查询，再基于全部已知锚点为新任务调度（支持集 Top-5，阈值 0.2，信息损失上限 0.10）。查询时用完整任务文本检索所有本地物体。新物体默认驻留，改变策略需重新建图。
- **Vanilla。** 使用历史查询快照，仅包含至少检测到 3 次的物体。Apartment、Office 每 100 帧合并一次，Cubicle 每 20 帧一次；CG + PORTER 均为 20 帧。

[打包脚本](inputs.py)对特征向量做无损去重。压缩包不含原图、点云、候选排名或目标驻留方案。另附 Vanilla 末帧过滤前各物体的字节数，作为独立的体积参考，不作实测峰值。
