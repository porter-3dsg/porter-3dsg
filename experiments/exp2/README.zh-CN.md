# 实验 2 · 渐进压缩下的驻留决策（图 2）

[返回实验 2](../../README.zh-CN.md#实验-2渐进压缩下的驻留决策图-2) · [English](README.md)

随着卸载的载荷字节比例增加，机器人还能保留多少物体定位能力？

**实验设置。** 与实验 1 不同，图 2 仅使用冻结的 [ConceptGraphs](https://github.com/concept-graphs/concept-graphs) 地图。在 [JITOMA-Bench](https://github.com/CYandYue/JITOMA_Bench) 的 25 个 Tier 3 任务中，[五种策略](cg/policies.py)在每个任务开始时拥有相同的物体集合，仅改变载荷的卸载顺序。

**评估指标。** 在相同的字节卸载比例下，仅检索本地驻留的载荷，报告相对于 Keep-All 的 mRecall@3。卸载 95% 的载荷字节后，PORTER 的 mRecall@3 仍达到 Keep-All 的 85.25%。

[![图 2：相对 mRecall@3 随载荷字节卸载比例的变化](../../assets/fig2.png)](../../assets/fig2.png)

## 用 ConceptGraphs 复现图 2

完成[环境配置](../../README.zh-CN.md#环境配置)后，在仓库根目录执行：

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments.exp2.cg --download
```

图片和 CSV 表格保存在 `results/exp2/`。[ConceptGraphs 输入、评估协议与完整结果 →](cg/README.zh-CN.md)
