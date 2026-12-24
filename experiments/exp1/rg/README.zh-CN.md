# ReasoningGraph · 表 1

[实验 1](../README.zh-CN.md) · [English](README.md) · [ReasoningGraph 上游仓库](https://github.com/ntnu-arl/reasoning_hydra)

## 在 CPU 上快速验证

在**仓库根目录**执行以下命令。需要 Python 3.10+，安装 PORTER 后只依赖 NumPy，也可以复用[实验 2 环境](../../../README.zh-CN.md#环境配置)。

```bash
python -m pip install .
python -m experiments.exp1.rg --download
```

首次运行自动将 [porter-exp1-rg-v1.zip](https://github.com/porter-3dsg/porter-3dsg/releases/download/v1.1/porter-exp1-rg-v1.zip)（30.7 MiB）下载到 `data/`。包内含 35 次查询的场景快照、物体与文本特征、预测框与真值框、载荷字节数、观测时间和原始建图计时，不含 RGB-D、模型权重、预选驻留集合或定位得分。

三个场景均出现 `PASS` 后，打开 `results/exp1/rg/g10/table.md` 即可查看下表。程序先计算调度和定位结果，再与[参考值](expected_results.json)核对。`table.json` 保留未取整的指标，`queries.json` 记录各次查询的驻留 ID、字节数、信息损失、检索排名和 IoU。

| Scene | Method | IoU (%) | mR@1 (%) | mR@3 (%) | Objs | Peak | TPF (s/frame) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Apartment | Vanilla | 12.6 | 33.3 | 33.3 | 276 | 488 | 2.91 |
| Apartment | + PORTER | 12.6 | 33.3 | 33.3 | 5 | 92 | 2.91 |
| Office | Vanilla | 17.3 | 42.9 | 45.2 | 261 | 605 | 3.05 |
| Office | + PORTER | 17.3 | 42.9 | 45.2 | 4 | 83 | 3.05 |
| Cubicle | Vanilla | 12.9 | 22.2 | 29.6 | 149 | 260 | 2.92 |
| Cubicle | + PORTER | 12.9 | 22.2 | 29.6 | 4 | 59 | 2.92 |

**离线运行。** 已下载时可省略 `--download`，或用 `--archive /path/to/porter-exp1-rg-v1.zip` 指定文件，无需解压。只验证单个场景可加 `--scenes cubicle --output results/rg-cubicle`。如需验证 5% 约束，运行 `python -m experiments.exp1.rg --guard-fraction 0.05`，结果另存至 `g05/`。

## 评测口径

- **驻留决策。** 每次仅使用截至查询帧的观测重新聚类，物体 ID 只在该快照内有效。Vanilla 保留全部载荷，[PORTER](replay.py) 从相同的全本地状态独立规划。主表使用 **10% 信息损失上限**，不设字节上限。去除指令前缀的查询短语作为唯一需求，支持集合取前 5，阈值为 0.2。保留观测中每个有有效深度的掩码像素按 XYZ 共 12 字节估算。该回放不模拟跨任务的实际传输，也不测量 RAM。
- **物体定位。** 仅在驻留对象中按 OpenCLIP ViT-H-14 掩码特征与文本的余弦相似度排序。前 3 名与对应的 Tier 1 真值框计算[有向框 IoU](geometry.py)（完整边长，20 万个采样点，随机种子 0）。IoU 为首位结果的平均重叠度；mR@k 对 0.1、0.2、0.3 三档阈值的命中率取平均。
- **效率。** Objs 是查询时的平均驻留数。Peak 根据全场景各物体第 5 次保留观测的时间（不足 5 次时取最后一次）估算查询之间新增的物体数，并计入首尾时段。两行共用 Vanilla 采集时实测的 TPF，不含离线聚类、调度或传输。

## 可选：从 RGB-D 重新建图

1. 在独立的 ROS Noetic 环境中按[采集说明](capture/README.md)运行。评测物体由 YOLOE/CLIP 检测记录生成，Hydra 后端的逐帧回执用于计时。
2. 保留采集说明中的路径变量，在该环境下为每个场景生成 7 个输入文件。全图清单使用 1.3 倍框，查询快照不放大框。若复用原始文本特征，可将 `--clip-pretrained "$CLIP"` 换为 `--query-cache /path/to/unpacked-zip`，指向解压后的文件目录。

```bash
python experiments/exp1/rg/prepare/rebuild.py \
  --artifacts "$ARTIFACTS" --annotations "$JITOMA/annotations" \
  --baseline-reports "$REPORTS" --clip-pretrained "$CLIP" \
  --device cuda:0 --out data/rg-rebuilt
```

3. 切回前述 Python 3.10+ 环境。新采集的检测结果和耗时可能不同，此模式只校验任务数量和损失约束，不要求复现原始分数。

```bash
python -m experiments.exp1.rg --input-dir data/rg-rebuilt --new-capture
```

请遵守 [JITOMA-Bench](https://github.com/CYandYue/JITOMA_Bench)、[Clio](https://github.com/MIT-SPARK/Clio)、[OpenCLIP](https://github.com/mlfoundations/open_clip) 和[采集依赖](capture/THIRD_PARTY_NOTICES.txt)的使用条款。
