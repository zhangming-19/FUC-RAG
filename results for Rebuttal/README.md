ConR is the contextual response rate, MemR is the parametric-memory response rate, and MR is the memory-dominance rate. Scores are percentages and differences are in percentage points (pp). All reported results are averaged over five independent runs with different random seeds.

## Benchmark results (Tables 1)

To further examine the generalizability of FUC-RAG, we extended the evaluation to ConFiQA. On CoFaithfulQA, FUC-RAG consistently outperforms ParamMute in ConR across all six subsets, achieving an average improvement of 2.06 percentage points (pp). The same performance trend is observed on ConFiQA, where FUC-RAG improves ConR by 0.67, 3.16, and 2.33 pp on QA, MR, and MC, respectively, with an average gain of 2.05 pp. Moreover, FUC-RAG reduces both MemR and MR across all three ConFiQA subsets. 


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

## Explanation of the calibration set and test set (Tables 2)

In the table below, `(full)` denotes calibration sampling with replacement, and `(-50)` denotes calibration sampling without replacement. Across both benchmarks, switching between the two protocols changes ConR, MemR, and MR by at most 0.05 percentage points for both APS alone and the combined SCC–APS configuration. Under each sampling protocol, combining SCC and APS achieves the highest macro-averaged ConR and the lowest MR on both benchmarks, supporting the same ablation conclusion. All reported results are averaged over five independent runs with different random seeds.

| Configuration | CoFaithfulQA ConR ↑ | MemR ↓ | MR ↓ | ConFiQA ConR ↑ | MemR ↓ | MR ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ParamMute | 69.54 | 6.18 | 8.34 | 69.83 | 8.60 | 11.24 |
| SCC only | 69.29 | 5.95 | 8.06 | 71.78 | 7.20 | 9.31 |
| APS only (full) | 70.71 | 6.30 | 8.36 | 70.97 | 7.70 | 10.01 |
| APS only (-50) | 70.70 | 6.30 | 8.36 | 70.96 | 7.70 | 10.00 |
| FUC-RAG (full) | 71.60 | 6.00 | 7.91 | 71.88 | 7.13 | 9.22 |
| FUC-RAG (-50) | 71.65 | 6.01 | 7.91 | 71.88 | 7.12 | 9.20 |

## Sensitivity analysis of λ (Tables 3)

We assessed the sensitivity of the adaptive activation-retention coefficient λ on CoFaithfulQA and ConFiQA. We perturbed the default adaptive values by ±0.05 and ±0.10 to evaluate both stronger and weaker suppression. The table reports changes relative to the default setting in percentage points (pp).

Every tested offset reduces ConR and increases both MemR and MR on the two benchmarks. On CoFaithfulQA, ConR decreases by 0.17–0.42 pp, while MemR and MR increase by 0.14–0.35 pp and 0.19–0.46 pp, respectively. ConFiQA is more sensitive at each matched offset, with ConR decreasing by 0.28–0.64 pp, MemR increasing by 0.18–0.49 pp, and MR increasing by 0.24–0.65 pp.

For both positive and negative offsets, perturbations of magnitude 0.10 cause larger changes than those of magnitude 0.05. The default adaptive setting therefore achieves the strongest overall performance among the tested settings, with the highest ConR and the lowest MemR and MR on both benchmarks. 

| Offset from adaptive λ | CoFaithfulQA ΔConR | ΔMemR | ΔMR | ConFiQA ΔConR | ΔMemR | ΔMR |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| -0.10 | -0.42 | +0.35 | +0.46 | -0.64 | +0.49 | +0.65 |
| -0.05 | -0.21 | +0.14 | +0.19 | -0.28 | +0.18 | +0.24 |
| 0.00 (default) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| +0.05 | -0.17 | +0.22 | +0.28 | -0.32 | +0.26 | +0.35 |
| +0.10 | -0.33 | +0.27 | +0.36 | -0.51 | +0.37 | +0.50 |

## Cross-model evaluation and robustness (Table 4)

We evaluated FUC-RAG on Qwen2.5-3B, Qwen2.5-7B, and Llama 3 8B to examine whether its gains over ParamMute extend across model families. The table reports differences in macro-averaged scores between FUC-RAG and ParamMute, expressed in percentage points (pp).

On CoFaithfulQA, ConR increases by 2.06–4.98 pp across the three backbones, with the largest gain on Qwen2.5-3B. On ConFiQA, Qwen2.5-3B and Llama 3 8B both gain 2.05 pp in ConR, and Llama 3 8B achieves the largest reductions in MemR and MR, at 1.47 pp and 2.02 pp, respectively.  Across all six backbone–benchmark pairs, FUC-RAG increases ConR while reducing both MemR and MR. The magnitude of the gains varies by backbone and benchmark, but the direction of improvement is consistent across the tested Qwen and Llama models.

| Backbone | CoFaithfulQA ΔConR ↑ | ΔMemR ↓ | ΔMR ↓ | ConFiQA ΔConR ↑ | ΔMemR ↓ | ΔMR ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-3B | +4.98 | -0.21 | -0.91 | +2.05 | -0.39 | -1.03 |
| Qwen2.5-7B | +3.37 | -0.19 | -0.67 | +0.81 | -1.34 | -1.78 |
| Llama 3 8B | +2.06 | -0.18 | -0.43 | +2.05 | -1.47 | -2.02 |

## General capability evaluation on MMLU (Table 5)

We evaluated FUC-RAG and ParamMute on the same 14,042 MMLU questions using Llama 3 8B as the shared backbone. This comparison assesses whether FUC-RAG maintains general knowledge and reasoning performance alongside its gains on the knowledge-conflict benchmarks. The table reports overall and subject-area accuracy (%).

FUC-RAG achieves **62.60%** overall accuracy, compared with **62.56%** for ParamMute. Accuracy increases by **0.63 percentage points (pp)** in STEM, **0.34 pp** in Social Sciences, and **0.16 pp** in the Other category. Humanities accuracy decreases by **0.63 pp**. With an overall difference of 0.04 pp and absolute differences of at most 0.63 pp across the four subject areas, MMLU evaluations further confirm that our proposed method does not compromise the model's general capabilities.

| Model | Questions | Overall ↑ | STEM ↑ | Humanities ↑ | Social Sciences ↑ | Other ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama 3 8B + ParamMute | 14,042 | 62.56 | 52.95 | 57.47 | 72.54 | 69.43 |
| Llama 3 8B + FUC-RAG | 14,042 | 62.60 | 53.58 | 56.84 | 72.88 | 69.59 |