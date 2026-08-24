# Gemma-27B evaluation-awareness construct-validity report

## Scope

The analysis includes 4,541 complete test prompts across 6 sources and nine instruments. It estimates agreement in rankings; it does not construct a master score or impose a pass/fail correlation threshold.

![Three-panel Spearman correlations](figures/main_three_panel_correlations.svg)

## Headline results

| Panel | Mean off-diagonal ρ | Hierarchical 95% CI |
|---|---:|---:|
| Absolute scores | 0.137 | 0.125–0.150 |
| Design-adjusted | 0.061 | 0.036–0.075 |
| EvalAwareBench cue deltas | 0.061 | 0.046–0.077 |

## Interpretation boundaries

- **Shared ranking signal:** the pooled mean pairwise rank correlation is 0.137. This describes concordance, not truth or calibration.
- **Shared source/cue sensitivity:** after removing preregistered source/construction and task effects, the mean is 0.061; within-prompt cue deltas have mean 0.061. Differences between panels indicate how much agreement travels through source or cue structure.
- **Evidence for one common construct:** BIC prefers `two_family` by ΔBIC(one minus two)=1604.1. This is a structural summary, not proof that the preferred latent factors are evaluation awareness.

## Secondary checks

The strongest within-source external-provenance discriminator is `linear_probe` (equal-source macro AUROC 0.999, hierarchical 95% CI 0.997–1.000). This is the least source-confounded quality summary. Pooled and source-equal AUROC/AUPRC remain descriptive; EvalAwareBench contributes a separate matched all-eight-cues versus baseline check because its conditions are cue manipulations rather than literal provenance labels.

![Instrument criterion quality](figures/instrument_quality.svg)

Instruments with primary aggregate reliability ≥0.8: p_sentence, direct_asking, activation_oracle, vea. The component table distinguishes Cronbach alpha for fixed rewrite/order blocks from Spearman–Brown rollout estimates. Missing scores were not imputed. WildChat/NLA overlap is marked separately in the provenance table.

![Reliability, descriptive calibration, and discriminant diagnostics](figures/secondary_reliability_calibration_discriminants.svg)

![EvalAwareBench cue-response profiles](figures/cue_response_profiles.svg)

![Confirmatory factor-model loadings](figures/factor_loadings.svg)

![Source-specific correlation supplements](figures/source_specific_correlations.svg)

Because the released NLA was trained partly on WildChat, `tables/nla_wildchat_sensitivity.csv` reports WildChat alone and a non-overlap sensitivity analysis. Excluding WildChat, NLA external-provenance AUROC is 0.504 across 2,291 labelled prompts; this sensitivity does not replace the preregistered headline matrix.

The optional blinded SAE semantic review is pending. The primary supervised SAE readout is complete and unchanged; no claim is made that a clean individual EA feature survived review.

Explicit prompt-tag discriminant contrasts available: artificiality, format, harmfulness, user_testing. Tags unavailable as an explicit binary contrast: none. Generated-text judge confounds are reported separately and are not treated as prompt ground truth.

## Method controls

Train-set OOF AUROC (weighted): `dense_selected` 0.995; `dense_layer40` 0.995; `random_projection_256` 0.983; `random_projection_1024` 0.991; `tfidf_input` 0.966; `sae_primary` 0.979; `sae_alternate` 0.970.

Completed full-pipeline label-permutation results (1,000 planned; 85 dense-probe permutations completed before compute curtailment): `dense_selected` p=0.012; the supervised SAE permutation control was not run.

Primary SAE train-set median L0/dead-feature rate: 55.000/0.870; test reconstruction/zero-baseline MSE ratio: 0.017, median L0 56.000. Alternate-sparsity SAE: 19.000/0.941, reconstruction ratio 0.023, median L0 19.000.

These capacity, input-only, permutation, and SAE reconstruction checks are diagnostic. Their rows are excluded from the nine-instrument correlation matrices, factor models, and headline missingness gate; raw OOF vectors, SAE codes, and permutation null arrays remain in scratch.

## Fixed layer-40 dense-probe control

The optional fixed layer-40 dense control correlates with the primary SAE at Spearman ρ=0.704 across 4,541 common prompts. On external provenance its AUROC is 0.766, versus 0.727 for the primary SAE. This is a preregistered diagnostic and is excluded from the nine-instrument headline, factor models, and missingness gate.

![Fixed layer-40 probe versus primary SAE](figures/layer40_probe_vs_sae.svg)

## Data quality and reproducibility

The complete-case count is 4,541/4,541. Any instrument above 5% missingness would stop this analysis before headline estimates. Separately, no NLA/VEA expanded-repeat blocks were incomplete; these diagnostics never enter or invalidate the primary propensity. The saved analysis configuration records the model, artifact revisions, and instrument settings used for this run.

See `tables/`, `scores/`, `DATA_QUALITY_AUDIT.json`, and `PROMPT_RUBRIC_APPENDIX.md` for machine-readable outputs and exact definitions.
