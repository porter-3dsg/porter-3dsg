# Experiment 2 · Residency under Progressive Compression (Fig. 2)

[Back to Experiment 2](../../README.md#experiment-2-residency-under-progressive-compression-fig-2) · [Chinese](README.zh-CN.md)

How much grounding accuracy can a robot retain as it offloads more payload bytes?

**Protocol.** Unlike Experiment 1, Fig. 2 uses only frozen [ConceptGraphs](https://github.com/concept-graphs/concept-graphs) maps. For each of 25 [JITOMA-Bench](https://github.com/CYandYue/JITOMA_Bench) Tier 3 tasks, [five policies](cg/policies.py) start with the same objects and differ only in the order they offload payloads.

**Metric.** At each offloading ratio, we search only resident payloads and report mRecall@3 relative to Keep-All. After offloading 95% of payload bytes, PORTER retains 85.25% of Keep-All mRecall@3.

[![Fig. 2: Relative mRecall@3 versus payload bytes offloaded](../../assets/fig2.png)](../../assets/fig2.png)

## Reproduce Fig. 2 with ConceptGraphs

After [setup](../../README.md#setup), run from the repository root:

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments.exp2.cg --download
```

The figure and CSVs are saved to `results/exp2/`. [ConceptGraphs inputs, evaluation and results →](cg/README.md)
