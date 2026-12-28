# 实验 1 · 跨建图系统的驻留管理（表 1）

[返回实验 1](../../README.zh-CN.md#实验-1跨建图系统的驻留管理表-1) · [English](README.md)

在 [JITOMA-Bench](https://github.com/CYandYue/JITOMA_Bench) 的 Apartment、Office 和 Cubicle 三个场景中评估 35 个 Tier 2 任务。定位指标为 Top-1 3D IoU，以及在 IoU 阈值 0.1、0.2、0.3 上取平均的 mRecall@1/3。物体数只统计本地驻留的载荷，不计已卸载物体的锚点。

[![表 1：四种建图系统接入 PORTER 前后的定位精度与效率](../../assets/table1.png)](../../assets/table1.png)

## CPU 快速回放

在仓库根目录使用 Python 3.10+，安装后任选一项运行：

```bash
python -m pip install .
python -m experiments.exp1.cg --download
python -m experiments.exp1.rg --download
```

| 建图系统 | 调度方式 | 结果 |
| --- | --- | --- |
| [ConceptGraphs](cg/README.zh-CN.md) | 任务切换时调度，跨任务延续驻留状态 | `results/exp1/cg/g10/table.md` |
| [ReasoningGraph](rg/README.zh-CN.md) | 每次查询独立调度 | `results/exp1/rg/g10/table.md` |

**驻留约束。** 两种回放统一设置 `max_information_loss_fraction=0.10`，不另设字节上限，无需针对每个场景和载荷格式单独跑 Keep-All 来校准预算。CG 在 35 次调度完成时，按当时已知载荷总字节数计算的平均卸载率为 **99.50%**。

若以 Keep-All 峰值为基准，目标卸载 99%，先在 [CG 建图入口](cg/native/__main__.py)使用 `--calibrate-peak` 测量峰值，再用 `--budget-bytes B` 重新建图，其中 `B = peak_payload_bytes // 100`。两次调度之间，新观测仍会增加驻留量。
