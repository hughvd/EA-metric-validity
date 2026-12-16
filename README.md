# [What Do Evaluation Awareness Metrics Measure?](https://openreview.net/pdf?id=b6pe7P4Y89)

Hugh Van Deventer, Laura Ruis, and Joshua Joseph · *Can We Trust AI Evaluations* workshop at NeurIPS 2026

Do nine measures of evaluation awareness agree about which prompts look like evaluations to Gemma-3-27B-IT? We compare their rankings and binary classifications on 2,541 labeled test prompts. We also measure how their scores change across 2,000 EvalAwareBench conditions.

![Spearman correlations and Cohen's kappa for nine metrics](results/construct_validity/final/figures/headline_rank_binary_agreement.png)

The linear probe and SAE readout showed the strongest agreement (Spearman ρ = 0.781). Both learned from the same labels. A TF–IDF classifier using only prompt text nearly matched the probe's test AUROC when each dataset received equal weight (0.902 versus 0.909).

## Reproduce the results

From the repository root, run the following command with [uv](https://docs.astral.sh/uv/). It installs the analysis dependencies in an isolated environment. The analysis runs on CPU using the included scores, without model downloads, API keys, or cluster access.

```bash
uv run scripts/reproduce_results.py
```

The script writes to `reproduced/` and checks the recomputed statistics against the archived values. It exits with an error if they disagree.

| Output | Contents |
| --- | --- |
| `figures/main-panel.png` | Figure 1, pooled Spearman correlations and Cohen’s κ |
| `figures/per-dataset-corrs.png` | Figure 2, correlations for each dataset |
| `intervals.csv` | Group means and 95% intervals from 10,000 bootstrap samples |
| `table2.csv` | Training cross-validation results and permutation mean |
| `table3.csv` | Test AUROC, cue effects, and consistency |
| `table4.csv` | Train and test counts by dataset |

## What the command recomputes

The [prompt scores](results/construct_validity/final/scores/prompt_scores_wide.csv) and [TF–IDF predictions](results/construct_validity/final/tables/tfidf_test/predictions.csv) support the agreement, threshold, test AUROC, and cue analyses. Each prompt receives a threshold selected on the other four grouped folds. The bootstrap keeps these predictions fixed and resamples related prompts together.

Table 2 uses [saved training results](results/construct_validity/final/tables/method_controls.csv), including 85 dense probe permutations. Table 3 takes consistency from the [original repeat analysis](results/construct_validity/final/tables/instrument_quality_summary.csv). Table 4 uses the [data manifest](results/construct_validity/manifests/data_manifest.json). Table 1 describes the metrics.

## Experiment details

The [configuration](configs/construct_validity_gemma27.json) records dataset and model revisions. See the [metric implementations](src/ea_probe_validity/instruments/), [judge calibration](results/construct_validity/calibration/review/CALIBRATION_REPORT.md), and [original cluster notes](docs/original-workflow.md) for details of score collection. The original scoring run used about 125 H100 GPU-hours and GPT-5-mini for NLA and VEA judgments.

Please cite [the paper](CITATION.cff) if you use these results.
