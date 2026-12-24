<p align="center">
  <img src="./assets/iclr-2027.svg" alt="ICLR 2027" height="44">
</p>

<h1 align="center">PORTER：面向持久化三维场景图记忆的端云驻留管理</h1>

<p align="center">
  <a href="https://porter-3dsg.github.io/"><img src="./assets/project-page.svg" alt="HomePage" height="40"></a>
  <a href="https://openreview.net/forum?id=KAHOmLtOMn"><img src="./assets/openreview.svg" alt="OpenReview" height="40"></a>
  <a href="https://arxiv.org/abs/2609.33258"><img src="./assets/arxiv.svg" alt="arXiv" height="40"></a>
  <a href="./README.md"><img src="./assets/en.svg" alt="English" height="40"></a>
</p>

机器人每天都在积累新的观测，机载内存却是有限的。**PORTER** 为场景图中的每个物体保留轻量锚点（anchor），再根据当前任务决定哪些点云、历史图像等载荷（payload）需要留在本地，哪些可以卸载到云端。

<p align="center">
  <a href="./assets/fig3-deployment.jpg"><img src="./assets/fig3-deployment.jpg" width="100%" alt="移动机器人、四个任务、室内点云地图和各任务起点的相机视角"></a>
  <br>
  <em>图 3 · 实机实验。任务四需要再次找到电视和门，PORTER 拉回了 9 个物体的载荷。</em>
</p>

## 最新动态

- [**PORTER**](https://openreview.net/forum?id=KAHOmLtOMn) 已被 **ICLR 2027** 接收。

## 目录

- [环境配置](#环境配置)
- [核心库](#核心库)
  - [小测试](#小测试)
- [实验](#实验)
  - [实验 1：跨建图系统的驻留管理（表 1）](#实验-1跨建图系统的驻留管理表-1)
    - [快速复现 ReasoningGraph 的两行结果](#快速复现-reasoninggraph-的两行结果)
  - [实验 2：渐进压缩下的驻留决策（图 2）](#实验-2渐进压缩下的驻留决策图-2)
    - [快速复现图 2](#快速复现图-2)
    - [从 RGB-D 重新建图](#从-rgb-d-重新建图)
- [引用](#引用)

## 环境配置

在仓库根目录按需选择一种方式：

1. **安装核心库。** 在 Python 3.10+ 环境中执行 `python -m pip install .`。核心库和 [ReasoningGraph 快速复现](#快速复现-reasoninggraph-的两行结果)均只依赖 NumPy。
2. **[小测试](#小测试)和[快速复现图 2](#快速复现图-2)。** 两者可以共用一个独立的 [Conda 环境](environment.yml)。如果只跑小测试，安装核心库即可。

   ```bash
   conda env create -f environment.yml
   conda activate porter-exp2
   export PYTHONNOUSERSITE=1
   python -m pip install --no-build-isolation --no-index '.[exp2,dev]'
   ```

3. **完整实验。** PORTER 是**与场景图构建方式无关的驻留管理层**（construction-agnostic residency layer）。按[目标建图系统](#实验)的说明配置环境，在兼容的 Python 3.10+ 环境中安装核心库。接入时需为建图系统适配物体记录，并由应用执行驻留计划。

## 核心库

布置阅读角需要**座位和灯**。椅子和沙发都能当座位，但卸载沙发后，椅子就成了唯一的选择。[PORTER](src/porter/planner.py) 每次移除**单位字节不可替代支持损失（ISE）最小**的载荷，再对剩余物体[重新排序](src/porter/policies.py)。

| 输入与输出 | 阅读角示例 |
| --- | --- |
| [任务](src/porter/tasks.py) | “布置阅读角” → “座位”和“灯”。 |
| [物体](src/porter/adapters.py) | 本地有椅子（1 MB）、沙发（2 MB），云端有灯（0.5 MB）。每个物体都有 CLIP 嵌入。 |
| [约束](src/porter/types.py) | 本地载荷不超过 1.5 MB，也可改为限制估计的任务信息损失比例。 |
| [计划](src/porter/reconciliation.py) | **保留**椅子，**卸载**沙发，**拉回**灯。实际传输由应用执行。 |

### 小测试

下面的代码可以直接运行，用二维向量模拟 CLIP 特征，任务分解结果预先给定。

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

只有远端没有副本的载荷才需要上传。如果 `cloud_objects` 中已有沙发的有效副本，它就会从 `upload_ids` 改列到 `evict_only_ids`。要改用 5% 的信息损失上限，将 `budget_bytes=1_500_000` 替换为 `max_information_loss_fraction=0.05`。

**接入建图系统。** 用自己的任务分解器和编码器替换固定需求与模拟向量。文本编码器接收一批文本，每条返回一个与物体嵌入处于同一特征空间的向量。物体记录中的点云、历史观测、存储路径等额外字段可由[适配器](src/porter/integrations/conceptgraphs.py)忽略。

**可扩展性。** 当 top-K、嵌入维度和需求数固定时，调度时间随物体数量线性增长。

## 实验

[**JITOMA-Bench**](https://github.com/CYandYue/JITOMA_Bench) 提供 Apartment、Office 和 Cubicle 三个场景的 RGB-D 轨迹、任务指令和三维物体标注。我们用 Tier 2 评估连续任务切换，用 Tier 3 评估多物体定位。

### 实验 1：跨建图系统的驻留管理（表 1）

表 1 对比四种建图系统在相同轨迹上接入 PORTER 前后的表现，涵盖 35 个 Tier 2 任务。指标包括物体定位精度、本地驻留载荷数量和平均每帧耗时（TPF）。[实验 1 设置 →](experiments/exp1/README.zh-CN.md)

<p align="center">
  <a href="./assets/table1.png"><img src="./assets/table1.png" width="100%" alt="表 1：四种三维场景图建图系统在三个场景中接入 PORTER 前后的物体定位精度与效率。"></a>
  <br>
  <em>表 1 · Objs 和 Peak 分别表示本地驻留载荷数量的均值和峰值。载荷卸载后，物体锚点仍保留在本地。</em>
</p>

| 上游建图系统 | 方法简介 |
| --- | --- |
| [ConceptGraphs](https://github.com/concept-graphs/concept-graphs) | 融合多帧 RGB-D 观测，构建开放词汇的三维物体地图。 |
| [ReasoningGraph](https://github.com/ntnu-arl/reasoning_hydra) | 在分层场景图中建模物体关系，支持任务推理。 |
| [Clio](https://github.com/MIT-SPARK/Clio) | 根据任务需求聚合物体片段并划分语义区域。 |
| [DAAAM](https://github.com/MIT-SPARK/DAAAM) | 在动态场景图中持续跟踪物体并生成语义描述。 |

#### 快速复现 ReasoningGraph 的两行结果

完成[环境配置](#环境配置)后，在仓库根目录运行以下命令，自动下载[预计算输入](https://github.com/porter-3dsg/porter-3dsg/releases/download/v1.1/porter-exp1-rg-v1.zip)（30.7 MiB），在 CPU 上核验表 1 的两行 ReasoningGraph 结果：

```bash
python -m experiments.exp1.rg --download
```

结果保存在 `results/exp1/rg/g10/table.md`。PORTER 在 10% 信息损失上限下为每次查询独立规划驻留集合。Peak 为离线估计值，两行共用同一次建图实测的 TPF。[回放细节与从 RGB-D 开始的完整流程 →](experiments/exp1/rg/README.zh-CN.md)

### 实验 2：渐进压缩下的驻留决策（图 2）

在 Tier 3 的 25 个任务中，[五种策略](experiments/exp2/cg/policies.py)从相同的冻结 ConceptGraphs 地图出发，仅改变载荷卸载顺序。随着卸载字节比例增加，我们评估各策略相对于 Keep-All 的 mRecall@3。[实验 2 设置 →](experiments/exp2/README.zh-CN.md)

<p align="center">
  <a href="./assets/fig2.png"><img src="./assets/fig2.png" width="100%" alt="图 2：PORTER 与四种基线在不同载荷字节卸载比例下的相对 mRecall@3。"></a>
  <br>
  <em>图 2 · 卸载 95% 的载荷字节后，PORTER 的 mRecall@3 仍为 Keep-All 的 85.25%。</em>
</p>

#### 快速复现图 2

使用精简地图包 [`porter-fig2-v1.zip`](https://github.com/porter-3dsg/porter-3dsg/releases/download/v1.0/porter-fig2-v1.zip)（6.1 MiB）即可跳过建图。每个场景对应一个压缩的 NumPy `.npz` 文件，包含物体 ID、物体与文本嵌入、预测三维框和载荷字节数。完成[环境配置](#环境配置)后，运行以下命令即可自动下载地图和标注，复现图 2：

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments.exp2.cg --download
```

输出的 `fig2.pdf`、`fig2.png` 和 CSV 表格保存在 `results/exp2/`。[离线复现、评估协议与完整结果 →](experiments/exp2/cg/README.zh-CN.md)

#### 从 RGB-D 重新建图

可选：先用 [ConceptGraphs](https://github.com/concept-graphs/concept-graphs) 在 JITOMA-Bench 上建图，自行转换输出格式，再用 PORTER [打包和评测](experiments/exp2/cg/README.zh-CN.md#重新建图)。

## 引用

```bibtex
@article{chang2026porter,
  title={PORTER: Edge-Cloud Residency for Persistent 3D Scene Graph Memory},
  author={Chang, Yue and Tian, Yifan and Peng, Jiajing and Huang, Dazhi and Chen, Rufeng and Zhang, Zhaofan and Chen, Li and Xie, Sihong},
  journal={arXiv preprint arXiv:2609.33258},
  year={2026}
}
```
