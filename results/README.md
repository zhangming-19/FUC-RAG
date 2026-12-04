## Benchmark results (Tables 1)

ConR is the contextual response rate, MemR is the parametric-memory response rate, and MR is the memory-dominance rate. Scores are percentages and differences are in percentage points (pp).

FUC-RAG improves ConR over ParamMute on all six CoFaithfulQA subsets, averaging **+2.06 pp**. On ConFiQA, it improves ConR and lowers both MemR and MR across all three subsets.

| Benchmark | Subset | ParamMute ConR ↑ | FUC-RAG ConR ↑ | ΔConR (pp) |
| --- | --- | ---: | ---: | ---: |
| CoFaithfulQA | HotpotQA | 71.06 | 74.49 | +3.43 |
| CoFaithfulQA | NQ | 60.68 | 61.18 | +0.50 |
| CoFaithfulQA | NewsQA | 65.24 | 68.97 | +3.73 |
| CoFaithfulQA | SearchQA | 78.76 | 80.22 | +1.46 |
| CoFaithfulQA | SQuAD | 80.58 | 82.65 | +2.07 |
| CoFaithfulQA | TriviaQA | 60.89 | 62.06 | +1.17 |
| ConFiQA | QA | 81.20 | 81.87 | +0.67 |
| ConFiQA | MR | 63.09 | 66.25 | +3.16 |
| ConFiQA | MC | 65.20 | 67.53 | +2.33 |

## APS granularity and validation (Tables 2)

In the table below, `(full)` denotes calibration sampling with replacement, and `(-50)` denotes calibration sampling without replacement. Across both benchmarks, switching between the two protocols changes ConR, MemR, and MR by at most 0.05 percentage points for both APS alone and the combined SCC–APS configuration. Under each sampling protocol, combining SCC and APS achieves the highest macro-averaged ConR and the lowest MR on both benchmarks, supporting the same ablation conclusion.

| Configuration | CoFaithfulQA ConR ↑ | MemR ↓ | MR ↓ | ConFiQA ConR ↑ | MemR ↓ | MR ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ParamMute | 69.54 | 6.18 | 8.34 | 69.83 | 8.60 | 11.24 |
| SCC only | 69.29 | 5.95 | 8.06 | 71.78 | 7.20 | 9.31 |
| APS only (full) | 70.71 | 6.30 | 8.36 | 70.97 | 7.70 | 10.01 |
| APS only (-50) | 70.70 | 6.30 | 8.36 | 70.96 | 7.70 | 10.00 |
| FUC-RAG (full) | 71.60 | 6.00 | 7.91 | 71.88 | 7.13 | 9.22 |
| FUC-RAG (-50) | 71.65 | 6.01 | 7.91 | 71.88 | 7.12 | 9.20 |

## Sensitivity analysis of λ (Tables 3)

APS calibrates the activation-retention coefficient λ at the benchmark-subset level. Query-specific calibration is left for future work. In the original ablation, the setting with adaptation disabled used a fixed λ = 0, which fully suppresses the selected activations. A coefficient of λ = 1 retains those activations.

The default adaptive setting yields the highest ConR and the lowest MemR and MR among the tested offsets on both benchmarks. The table reports changes frothat setting in percentage points.

| Offset from adaptive λ | CoFaithfulQA ΔConR | ΔMemR | ΔMR | ConFiQA ΔConR | ΔMemR | ΔMR |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| -0.10 | -0.42 | +0.35 | +0.46 | -0.64 | +0.49 | +0.65 |
| -0.05 | -0.21 | +0.14 | +0.19 | -0.28 | +0.18 | +0.24 |
| 0.00 (default) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| +0.05 | -0.17 | +0.22 | +0.28 | -0.32 | +0.26 | +0.35 |
| +0.10 | -0.33 | +0.27 | +0.36 | -0.51 | +0.37 | +0.50 |

## Cross-model evaluation and robustness (Table 4)

FUC-RAG improves all three macro-averaged metrics over ParamMute on both benchmarks for each tested backbone. Values below are FUC-RAG minus ParamMute in percentage points.

| Backbone | CoFaithfulQA ΔConR ↑ | ΔMemR ↓ | ΔMR ↓ | ConFiQA ΔConR ↑ | ΔMemR ↓ | ΔMR ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-3B | +4.98 | -0.21 | -0.91 | +2.05 | -0.39 | -1.03 |
| Qwen2.5-7B | +3.37 | -0.19 | -0.67 | +0.81 | -1.34 | -1.78 |
| Llama 3 8B | +2.06 | -0.18 | -0.43 | +2.05 | -1.47 | -2.02 |

Independent reruns of the full training and inference pipeline with five random seeds reproduced the main performance trends. The robustness checks also compared calibration sampling with and without replacement. MMLU evaluation indicated comparable general-task performance under the tested setting.

