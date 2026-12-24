# ConceptGraphs · 复现图 2

[返回实验 2](../README.zh-CN.md) · [English](README.md)

在三个冻结的 ConceptGraphs 场景上，用 25 个任务比较五种策略。脚本从特征重新计算排序、检索、三维重叠度和召回率，不需要从 RGB-D 重建地图，也不读取论文的实验结果文件。

**1. 下载并运行。** 安装好[实验 2 的依赖](../../../README.zh-CN.md#环境配置)后，在仓库根目录执行：

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments.exp2.cg --download
```

脚本将 [`porter-fig2-v1.zip`](https://github.com/porter-3dsg/porter-3dsg/releases/download/v1.0/porter-fig2-v1.zip)（6.1 MiB）和三份 JITOMA-Bench 标注缓存在 `data/` 下。之后执行 `python -m experiments.exp2.cg` 即可离线重跑。

使用已发布的地图包时，可运行 `python -m experiments.exp2.cg.verify`，核对每一步的卸载比例和召回率、五条曲线及 nAUC。

**2. 查看结果。** 打开 `results/exp2/` 下的 `fig2.pdf` 或 `fig2.png`。下表按载荷字节卸载比例对齐，报告**相对于 Keep-All 的 mRecall@3（%）**。数值 100 表示与全部载荷驻留时的表现相同，不代表绝对召回率达到 100%。

| 策略 | 50% | 60% | 75% | 85% | 95% | nAUC (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 62.95 | 55.41 | 42.95 | 18.69 | 4.26 | 57.46 |
| Largest-First | 86.89 | 86.89 | 45.90 | 36.07 | 14.75 | 72.98 |
| CLIP/Byte | 86.89 | 86.89 | 55.74 | 32.79 | 19.67 | 76.55 |
| Requirement/Byte | 90.16 | 86.89 | 78.69 | 36.07 | 24.59 | 80.74 |
| **PORTER** | **100.00** | **100.00** | **100.00** | **100.00** | **85.25** | **98.30** |

## 手动下载或离线准备数据

1. 打开 [Release v1.0](https://github.com/porter-3dsg/porter-3dsg/releases/tag/v1.0) → **Assets**，下载 **`porter-fig2-v1.zip`**。GitHub 自动生成的两个 **Source code** 压缩包是 `v1.0` 标签对应的源码快照，不含地图。将地图包保存为 `data/porter-fig2-v1.zip`，无需解压，也可以用 `--archive` 指定其他路径。
2. 如果只缺标注，执行 `python -m experiments.exp2.cg --download-annotations`。这条命令不会下载地图压缩包。
3. 完全离线运行时，还需将[三份 YAML 标注](https://github.com/CYandYue/JITOMA_Bench/tree/main/annotations/tier3_complex)（`apartment.yaml`、`cubicle.yaml`、`office.yaml`）放到 `data/JITOMA_Bench/annotations/tier3_complex/` 下。执行 `python -m experiments.exp2.cg`，不加下载参数；也可以用 `--benchmark /path/to/JITOMA_Bench` 指定已有的基准数据集根目录。

## 输出文件

结果默认保存在 `results/exp2/`。可用 `--output DIR` 为不同实验指定独立目录。

| 文件 | 内容 |
| --- | --- |
| `fig2.pdf`、`fig2.png` | 论文图 2 |
| `steps.csv` | 各任务和策略每一步的卸载物体 ID、累计字节数和绝对 mRecall@3 |
| `curves.csv` | 5,001 个字节卸载目标处的相对 mRecall@3（%），以及 Random 的样本标准差 |
| `summary.csv` | 五个指定卸载比例处的结果和精确归一化曲线下面积（nAUC） |

## 评估协议

- **输入：** 使用步长为 1、随机种子为 0 的冻结地图，分别为 Apartment（429 个物体、8 个任务）、Cubicle（229、11）和 Office（922、6）。每个任务都从全部载荷驻留开始。排序使用真值需求标签，不使用真值包围盒。
- **策略：** Random 对每个任务使用五个随机种子（0–4）。Largest-First 优先卸载最大的载荷。CLIP/Byte 使用完整指令，Requirement/Byte 使用各项需求特征的稠密加权均值，两者都优先卸载单位字节得分低的物体。PORTER 对每项需求取前 5 个支持物体，相似度阈值为 0.2，锚点支持度为 0，ISE 下限为 1e-6。卸载顺序取自动态选择记录，而非排序后的传输列表。
- **指标：** 每次卸载一个完整物体后，仅在驻留载荷中检索。将每个查询的前三个结果与所需真值组匹配，在三维 IoU 阈值 0.1、0.2 和 0.3 上平均召回率。包围盒的尺寸为完整边长。每个卸载目标取首次达到该比例的状态，不做插值。将 25 个任务的均值除以 Keep-All 均值（0.13555556），再对 Random 的多次运行取平均。面积按真实字节断点计算，不使用绘图网格。

## 重新建图

**使用已发布的地图包时，跳过本节即可。**

1. **外部建图与导出。** 用 [ConceptGraphs](https://github.com/concept-graphs/concept-graphs) 在 Apartment、Cubicle 和 Office 建图（步长 1，随机种子 0）。将每个场景的原生输出转换为 `manifest.json` 和 `catalog.npz`，放到 `<maps>/<scene>_stride1_seed0/` 下，场景名用小写。所需字段见 [prepare.py](prepare.py#L46-L76)。
2. **打包和评测。** 第一条命令补充文本特征并生成新的 ZIP，需要 `torch==2.8.0`、`torchvision==0.23.0` 和 `open_clip_torch==2.20.0`。第二条命令用这个 ZIP 重跑图 2 实验。

```bash
python -m experiments.exp2.cg.prepare --maps /path/to/maps \
    --benchmark /path/to/JITOMA_Bench --output data/my-maps.zip
python -m experiments.exp2.cg --archive data/my-maps.zip \
    --benchmark /path/to/JITOMA_Bench --output results/my-maps
```

自建地图用 `--archive` 指定，不加 `--download`。结果可能与论文不同。

使用相关资源时，请遵循 [JITOMA-Bench](https://github.com/CYandYue/JITOMA_Bench)、[Clio](https://github.com/MIT-SPARK/Clio)、[ConceptGraphs](https://github.com/concept-graphs/concept-graphs) 和 [OpenCLIP](https://github.com/mlfoundations/open_clip) 的使用条款。
