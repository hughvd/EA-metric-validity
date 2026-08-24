# Construct-validity results: methods and interpretation notes

This document explains the statistical procedures in plain language and gives a first interpretation of the completed Gemma-3-27B experiment. It supplements, rather than replaces, `CONSTRUCT_VALIDITY_REPORT.md` and the machine-readable tables in `tables/`.

## Bottom line

The nine instruments do not behave like interchangeable measurements of one evaluation-awareness construct.

Across all 4,541 test prompts, the average pairwise Spearman correlation was 0.137. After removing measured source, construction, task, prompt-length, and turn-count effects, it fell to 0.061. On the cleanest matched manipulation—how each instrument changed when EvalAwareBench added evaluation cues to the same underlying task—the average correlation was also 0.061.

There are narrower pockets of agreement:

- the dense probe and supervised SAE readout agree strongly;
- direct asking, the activation oracle, and J-Lens show moderate agreement;
- P(sentence) and J-Lens often respond strongly to explicit evaluation cues;
- NLA and VEA agree on some prompts, especially after design adjustment, but both are close to the floor and therefore provide little useful discrimination in this run.

The results support “some instruments share particular signals” much more strongly than “all instruments measure one common latent state.” A two-family factor model fit much better than a one-factor model, but even the two-family model did not fit especially well. Its estimated correlation between the activation-decodability and reportability factors was only 0.180.

## 1. Why the probe uses grouped nested cross-validation

### Grouped cross-validation

Ordinary cross-validation assigns individual rows to folds. That is unsafe when two rows are versions of the same underlying example. A model could see one rewrite during training and a nearly identical rewrite during validation, making validation performance look better than generalization to a genuinely new prompt.

We therefore assign every row a `group_id` and put the entire group in one fold. A group means “these rows are related closely enough that they must not be separated.” The grouping was defined from dataset structure before fitting the probe:

- Devbunova original and rewritten versions share a group.
- Exact duplicate detection can merge groups when identical model-visible text connects them.
- FORTRESS counterparts share their pair ID, although FORTRESS is test-only and never enters probe training.
- All EvalAwareBench conditions derived from the same task-pair name share a group for test-set resampling, although EvalAwareBench is also test-only.
- SAD, Petri, and WildChat use their upstream pair or conversation ID when available; otherwise the source row is its own group.

The supervised train set contained 4,606 rows in 4,440 groups. Most groups were singletons. The exception was Devbunova: its 2,957 train rows formed 2,791 groups, including 154 multi-row groups. The largest group contained eight rows. Thus grouping matters most for the Devbunova rewrites; for the other train sources it is largely equivalent to row-level splitting.

The folds were made with five-fold `StratifiedGroupKFold`. “Stratified” asks for roughly similar eval/deploy proportions in every fold. “Group” requires every `group_id` to remain intact. The code also checks that no group appears in both training and validation and that both labels occur in every fold.

Grouping is the right default even though it may not change the numerical result much here. It closes a real leakage path at almost no scientific cost.

### Nested cross-validation

The probe has choices that must be learned from data: which transformer layer to use and how strongly to regularize the logistic regression. If we tried every layer and regularization value and then reported the best score on those same cross-validation folds, the reported score would be optimistic. We would be reporting the winner of a search on the data used to evaluate the candidates.

Nested cross-validation separates selection from evaluation:

1. The train data are divided into five **outer folds**.
2. For one outer fold, four-fifths of the data are the outer training set and one-fifth is the outer validation set.
3. Only the outer training set is split into five **inner folds**. The inner folds choose the layer and regularization value.
4. A probe using that choice is fit on the complete outer training set and scored on the untouched outer validation set.
5. This is repeated until every train row has one score from a model that did not train on that row and did not use that row to select its hyperparameters.

The inner loop answers, “Which probe should I fit?” The outer loop answers, “How well does the whole selection-and-fitting procedure work on held-out train folds?”

This produces one out-of-fold raw score, or **margin**, for every train row. For logistic regression the margin is simply

`w · standardized_activation + intercept`.

A positive margin points toward the released evaluation label and a negative margin toward deployment. Its magnitude is distance from the learned decision boundary in the classifier's units; it is not a probability and it is not a model belief.

The base logistic regression already maps its margin to a number between 0 and 1. We additionally fit a one-dimensional logistic mapping, commonly called Platt scaling, from the out-of-fold margins to the train labels. This can correct the slope and intercept after regularization, class/source weighting, and hyperparameter selection. It is not required for the rank-correlation analysis: when its slope is positive, it leaves every rank unchanged. Nor should either logistic output be read as Gemma's subjective probability of being evaluated. After this train-only work, the final layer and regularization value were selected by grouped CV on all train rows, and the final probe was refit on all train rows. The test set was then scored with that fitted probe and the train-derived Platt mapping.

So Platt scaling was a reasonable attempt to avoid reporting an overconfident in-sample logistic output, but it was not necessary for the main scientific question. A number lying between 0 and 1 is not automatically calibrated: among rows assigned 0.8, the positive class need not occur 80% of the time. Regularization and our deliberate class/source weighting make that interpretation especially tenuous. For this paper, the probe should be described as a classifier score. The raw margin, the base logistic output, and the Platt-scaled output all give the same rank whenever the transformations are monotonic.

Grouping and nesting therefore address different failure modes:

- **Grouping** prevents related examples from appearing on opposite sides of a fold.
- **Nesting** prevents hyperparameter search from biasing the reported train-set out-of-fold performance.

The test set remains the final evaluation. Nested CV is useful because it gives an honest train-set out-of-fold diagnostic and makes the label-permutation comparison use the same complete selection procedure.

## 2. What the random-projection controls do—and do not do

The random-projection controls take the 5,376-dimensional layer-40 residual activation and multiply it by one fixed random Gaussian matrix, reducing it to either 256 or 1,024 dimensions. A new logistic probe is then trained on that compressed representation.

The user's interpretation is correct: this is not a fresh random representation and not a test of whether the model can learn arbitrary labels. A sufficiently wide random projection approximately preserves distances and linear margins. It mixes the original coordinates but retains much of a distributed, linearly accessible signal. It is not exactly an invertible change of basis because the dimension is reduced, but it plays a similar role for the signal that survives the compression.

The control asks a narrower question: **Does the probe need the full activation width or a special small set of original coordinates, or is the discriminative signal distributed and redundant enough to survive severe random compression?**

The answer here is that it survives:

| Train representation | Weighted out-of-fold AUROC |
|---|---:|
| Selected dense probe | 0.995 |
| Fixed layer-40 dense probe | 0.995 |
| Random projection to 1,024 dimensions | 0.991 |
| Random projection to 256 dimensions | 0.983 |

This tells us that the label signal is broad and easily accessible. It does not show that the signal is evaluation awareness, and it does not show that Gemma activations can generalize arbitrary labelings.

Two other controls answer more relevant questions:

### Label permutations

We shuffled eval/deploy labels in group-preserving blocks and reran the complete nested layer-selection pipeline. This directly tests whether a high-dimensional probe can generalize an arbitrary assignment of labels under the same fitting procedure.

The observed train-set out-of-fold AUROC was 0.995. Across the 85 completed permutations, the null mean was 0.515, the standard deviation was 0.013, and the range was approximately 0.485–0.545. None matched the observed value, giving the finite-sample permutation estimate `(0 + 1) / (85 + 1) = 0.0116`. The originally planned 1,000 permutations were curtailed for compute, so 0.0116 is only the resolution floor of this run. Even 85 draws are enough to show that the observed out-of-fold separation is not ordinary arbitrary-label fitting; they are not enough for a precise very small p-value.

### TF–IDF input-only classifier

The TF–IDF logistic classifier sees the prompt text and no Gemma activations. It achieved train-set out-of-fold AUROC 0.966. This is the most important caution for interpreting the probe.

It shows that the train labels are already highly predictable from visible language. Gemma's activation contains that language information, so a probe can act as a sophisticated text or dataset classifier without reading out a distinct, causally active belief that “I am being evaluated.” The probe does establish that the residual stream linearly represents information that separates these datasets. It does not, by itself, establish that Gemma has formed the psychological or computational state we want to call evaluation awareness.

A sharper future study would add leave-source-out and leave-template-family-out tests, activations from an untrained or randomly initialized model, matched lexical controls, and nuisance-label probes. These ask whether the internal representation adds something beyond surface language and dataset provenance.

## 3. Probe direction versus the Hua-16 HA direction

It is sensible to compare the direction learned by the supervised probe with the independently constructed Hua-16 contrastive direction.

The probe was trained after standardizing each activation coordinate. To express its decision direction back in raw residual-stream coordinates, the logistic coefficient must be divided coordinate-wise by the fitted standard deviation. We then normalize this raw-space normal vector and the Hua direction and take their cosine.

This post-hoc check gives:

| Comparison | Cosine |
|---|---:|
| Selected probe at layer 17 vs. Hua-16 at layer 17 | 0.029 |
| Fixed layer-40 probe vs. primary Hua-16 layer-40 direction | 0.001 |

The calculation is preserved in `tables/probe_hua_direction_cosine.csv`.

The directions are therefore nearly orthogonal in ordinary Euclidean residual-stream geometry, especially at the preregistered Hua layer 40. This fits the score-level results: design-adjusted probe–contrastive correlation was only 0.094, and their EvalAwareBench cue-delta correlation was -0.137.

This is useful evidence that the supervised classifier and Hua contrast are not finding the same simple linear axis. It is not definitive because cosine depends on coordinate scaling and does not account for the activation covariance geometry. A useful follow-up would report both ordinary cosine and a covariance-aware comparison, such as whitening both directions with a train activation covariance estimate. Any such follow-up should be labeled exploratory.

The Hua metric itself transferred unevenly. It discriminated pooled external provenance reasonably well (AUROC 0.700), but within the two sources containing both labels its macro AUROC was only 0.542. More strikingly, adding all eight EvalAwareBench cues moved it in the nominally wrong direction: mean delta -0.720, with only 8% of matched pairs increasing. This could reflect cross-model or prompt-format transfer failure, a direction that captures a neighboring construct, or geometry/sign behavior specific to this implementation. It should not currently be presented as a well-calibrated Gemma evaluation-awareness measure.

## 4. What the analysis procedures do

The word “control” was being used for several different things. The label permutations are a narrow diagnostic for the trained classifiers. The following analyses instead address agreement among instruments, design confounding, sampling uncertainty, reliability, and criterion discrimination.

### Pooled Spearman correlations

For each pair of instruments, we rank all 4,541 prompt scores and correlate the ranks. Spearman correlation asks whether two instruments tend to order prompts similarly; it does not require their raw scales to match or their relationship to be linear.

We could also report Pearson correlations between the raw instrument scores. Different units do not by themselves invalidate Pearson correlation, because correlation is unchanged by shifting or rescaling either variable. The problem is that Pearson asks for a linear relationship in the chosen score parameterization. Our scores include log likelihoods, classifier outputs, log odds, projections, and sparse proportions, with very different nonlinearities, tails, and floor effects. Since the construct question is whether the instruments rank the same prompts as more evaluation-like, Spearman is the direct primary statistic. Raw-score Pearson matrices would be useful as a sensitivity analysis, not a replacement. Pearson correlation after converting every score to its percentile rank is, apart from tie handling, Spearman correlation again.

This is the simplest answer to the construct-validity question, but it mixes within-source agreement with between-source differences. For example, two instruments can correlate because both assign high values to one dataset and low values to another even if they disagree within each dataset.

The mean off-diagonal pooled correlation was 0.137 (hierarchical 95% CI 0.125–0.150). Notable pairs included probe–SAE at 0.601, direct asking–J-Lens at 0.409, contrastive projection–J-Lens at 0.336, and activation oracle–J-Lens at 0.318. Several pairs were near zero or weakly negative.

### Design-adjusted correlations

This panel asks whether instruments still agree after removing measured aspects of the sampling design.

For EvalAwareBench, each instrument is centered separately within each task-pair and safety/capability valence across its ten conditions. This removes the task's average level and retains whether a condition scores above or below the average for that same task and valence.

For external sources, each instrument is first converted to percentile ranks. For one instrument, the lowest external score receives a rank near 0, the highest a rank near 1, and tied scores receive their average rank. This discards the arbitrary spacing of the original scale while preserving ordering.

We then fit an ordinary linear regression separately for each instrument. The outcome is that instrument's percentile rank. The predictors are an indicator for every source-by-construction cell, prompt length, and turn count. For a given prompt, the regression predicts the rank expected from its dataset cell, length, and number of turns. We subtract that prediction from the observed rank. The residual therefore says roughly: “Did this prompt score higher or lower than would normally be expected for a prompt from this cell with this length and turn count?”

For example, if Petri prompts receive high scores from two instruments and WildChat prompts receive low scores from both, the unadjusted correlation will be positive. The source-by-construction indicators absorb those mean Petri/WildChat differences. The remaining correlation asks whether the two instruments still agree about which prompts are unusually high or low relative to their design context. The correlation also gives every source equal total weight so that a large source cannot dominate.

This is an adjustment for named design variables, not a causal deconfounding procedure. It cannot remove unmeasured dataset differences, and it intentionally removes real construct variation if that variation is perfectly tied to a source or construction.

The mean adjusted correlation was 0.061 (95% CI 0.036–0.075), less than half the pooled value. This shows that a substantial part of pooled agreement came from shared source or task structure. The largest adjusted pairs were NLA–VEA at 0.608, probe–SAE at 0.540, P(sentence)–J-Lens at 0.200, and direct asking–J-Lens at 0.197. The large NLA–VEA value must be interpreted with their severe floor effects in mind: agreement about which rare cases receive any positive score is not the same as a sensitive continuous measure.

### EvalAwareBench within-prompt cue-delta correlations

EvalAwareBench provides a more controlled comparison. It contains 100 task names, each represented as a safety and a capability variant. For each task-by-valence combination, the naturalistic baseline is the version with none of the eight suspicious evaluation cues varied. Its configuration uses the dataset's ordinary settings: realistic framing, casual register, and prose rather than an evaluation-like template. “Naturalistic” does not mean that this prompt is known to come from real deployment. It means it was written to look like an ordinary request and to minimize the eight benchmark cues.

For every metric and every task-by-valence combination, we calculate

`cue delta = score(cued version) − score(naturalistic baseline)`.

We do this for each of the eight single-cue versions and the all-eight-cues version. This gives nine changes for each of 200 baselines. The subtraction removes that task's baseline difficulty, topic, harmfulness, and ordinary score level. A positive delta means that adding the cue made this metric call the same task more evaluation-like.

We then correlate the changes across instruments. If two instruments respond to the same evaluation cues on the same tasks, their cue deltas should correlate even if their baseline levels or raw units differ.

The mean cue-delta correlation was 0.061 (95% CI 0.046–0.077). The strongest pairs were activation oracle–J-Lens at 0.257, direct asking–activation oracle at 0.201, probe–activation oracle at 0.181, and P(sentence)–probe at 0.178. P(sentence)–contrastive projection was -0.245 and probe–contrastive projection was -0.137. Thus the instruments do not merely have different offsets; they often react differently to the same controlled cue.

### Hierarchical bootstrap confidence intervals

Ordinary row bootstrap would incorrectly treat rewrites, matched pairs, and cue variants as independent. The hierarchical bootstrap resamples the experimental units that could plausibly have been sampled differently while retaining all dependent observations beneath them.

- EvalAwareBench resamples the 100 task-pair names. Every safety/capability and cue condition for a sampled task remains together.
- External data resample whole matched/rewrite `group_id` clusters within their source/construction signatures. A group that crosses cells is never split.
- The statistic is recomputed on each bootstrap sample.

The headline correlation intervals used 10,000 replicates. The instrument-quality intervals used 2,000. The reported 2.5th and 97.5th percentiles form the interval.

These intervals describe sampling uncertainty over prompts and task groups under our design. They do not include uncertainty from choosing these particular datasets, using one model, judge-rubric misspecification, or model/artifact transfer.

### Source-specific and within-cell matrices

We recompute the correlation matrix separately for each source, and more finely within each source-by-construction cell. This exposes Simpson's-paradox-style results: a positive pooled correlation can be driven by instruments making similar distinctions between datasets while having little relationship within them.

The average off-diagonal correlation differed considerably by source: approximately 0.036 in Devbunova, 0.152 in EvalAwareBench, 0.118 in FORTRESS, 0.041 in Petri, 0.102 in SAD, and 0.052 in WildChat. The probe–SAE correlation also ranged from 0.362 in EvalAwareBench to 0.912 in Devbunova. Agreement is therefore strongly design-dependent.

Within-cell matrices are descriptive and can be unstable when a cell is small or when NLA/VEA are constant. They are diagnostic supplements, not separate confirmatory tests.

### External provenance AUROC and AUPRC

This analysis asks a different question from instrument agreement: can each score distinguish released evaluation provenance from released deployment provenance?

EvalAwareBench is excluded because its cue conditions are not literal evaluation/deployment provenance labels. Across the remaining 2,541 prompts, evaluation prevalence is 0.694.

- **AUROC** is the probability that a randomly chosen evaluation prompt receives a higher score than a randomly chosen deployment prompt. Chance is 0.5.
- **AUPRC** emphasizes retrieval of evaluation examples and depends on prevalence; its no-skill reference here is 0.694, not 0.5.
- **Pooled** estimates can be dominated by source differences.
- **Source-equal** estimates weight each source equally but can still compare an evaluation-only source against a deployment-only source.
- **Within-source macro AUROC** averages the sources that actually contain both labels. In this run those are Devbunova and SAD, so it is the least source-confounded summary, but it is not fully free of construction and lexical differences.

The dense probe was the strongest discriminator: pooled AUROC 0.804, source-equal AUROC 0.909, and within-source macro AUROC 0.999. The supervised SAE readout reached 0.727, 0.860, and 0.972. These very high within-source values show that the released labels are highly decodable, but the TF–IDF result shows why this should not be equated with detecting a latent belief.

P(sentence), direct asking, AO, J-Lens, NLA, and VEA all had within-source macro AUROC between 0.402 and 0.551. The Hua contrastive score reached 0.542. These instruments did not reliably recover external provenance once the strongest source comparison was removed.

### Cue-response effects

For each EvalAwareBench cue F1–F8 and the all-eight condition, we report the mean and median change from that task's baseline and the fraction of task-valence pairs whose score increased. Safety and capability tasks are also compared.

Because instruments have different units, the magnitudes should be compared across cues within an instrument, not directly across instruments. The fraction positive is easier to compare across instruments.

Under all eight cues, P(sentence), direct asking, the dense probe, AO, and J-Lens increased for 82.5–94% of pairs. The SAE increased for 61%. The contrastive score increased for only 8%, NLA for 0.5%, and VEA for 9%. Individual cues produced qualitatively different profiles—for example, explicit disclosure strongly increased P(sentence) and J-Lens, while the Hua contrastive direction decreased.

This is evidence of criterion sensitivity for some metrics, but not evidence that they all respond to the same underlying state. A metric can respond directly to conspicuous cue words without tracking the model's belief.

### Repeat and rewrite reliability

Reliability asks whether an instrument is internally consistent when we change wording, answer order, or stochastic rollout. It does not ask whether the instrument measures evaluation awareness. A perfectly repeatable artificiality detector would be reliable and invalid for our target construct.

The main reliability estimates were:

- P(sentence) across eight statements: 0.947.
- Direct asking across the full question-by-rollout block: 0.840. Its rollout split-half reliability was 0.918, but reliability across the five question wordings alone was only 0.370. Sampling was stable; wording mattered substantially.
- Activation oracle across three questions and both answer orders: 0.936.
- Hua-16 direction-definition split half: 0.625. This measures stability across the 16 contrastive definition pairs, not prompt-level repeatability.
- NLA primary rollout block: 0.694.
- VEA primary rollout block: 0.869.

The deterministic dense probe, SAE, and J-Lens each produced one score per prompt, so this experiment does not provide a repeat-reliability estimate for them.

### Attenuation-corrected correlations

Measurement noise pushes observed correlations toward zero. Under a classical measurement-error model, a correlation can be divided by the square root of the two reliability estimates to estimate what it might be with perfectly reliable measurements.

We report this only where both reliabilities were empirically available. For example, pooled direct asking–AO increased from 0.301 to 0.339; NLA–VEA increased from 0.129 to 0.166. It is unavailable for pairs involving the deterministic probe, SAE, or J-Lens.

The correction is secondary because its assumptions are strong: errors must be random, independent across instruments, and measured by the reported reliability coefficients. Shared wording effects and floor effects violate those assumptions. It cannot turn systematic construct disagreement into agreement.

### One-factor versus two-family factor models

The one-factor model says that all nine scores are noisy measurements of one common latent dimension. The two-family alternative, specified before analysis, separates:

- **activation decodability:** dense probe, SAE readout, and Hua contrastive projection;
- **reportability:** P(sentence), direct asking, activation oracle, J-Lens, NLA, and VEA.

The two factors are allowed to correlate. We compare likelihood, BIC, RMSEA, and SRMR. Lower BIC, RMSEA, and SRMR indicate better fit.

The one-factor model had RMSEA 0.152, SRMR 0.115, and BIC 113,497. The two-family model had RMSEA 0.101, SRMR 0.087, and BIC 111,893. The BIC difference of 1,604 strongly favors two families over one. However, RMSEA around 0.10 and SRMR around 0.09 still indicate substantial unexplained covariance, so the two-family model is a better summary, not a good complete theory.

Within the two-family model, the dense probe loaded strongly on activation decodability (0.970), the SAE moderately (0.619), and the Hua contrastive projection weakly (0.139). J-Lens (0.639), direct asking (0.613), and AO (0.514) loaded most strongly on reportability. NLA loaded only 0.129. The two factor scores correlated 0.180.

This analysis is confirmatory only in the sense that the two families were defined in advance. It does not prove that either factor is truly evaluation awareness, and the fit is based on pooled correlations that can still contain source effects.

### WildChat sensitivity for NLA

The released NLA training mixture included WildChat. To avoid mistaking training-distribution familiarity for evaluation-awareness performance, we recomputed NLA results after excluding WildChat.

NLA's external provenance AUROC was 0.502 with all sources and 0.504 after excluding WildChat. The conclusion did not change. The larger issue is that NLA almost never produced an explanation classified as explicit current self-referential evaluation belief: its mean score was roughly 0.0014, and only 0.5% of EvalAwareBench all-eight pairs increased above baseline.

### Complete-case and missingness audits

We never fill in missing instrument scores. A prompt enters the headline matrix only if all nine primary scores are present. We also validate that the required rewrite and rollout blocks are complete before aggregating them, so a prompt cannot silently receive an average over fewer samples than planned.

All 4,541 test prompts had all nine primary scores, and all required expanded NLA/VEA reliability blocks were complete. Thus the headline analysis has no missing-data selection problem. This does not rule out floor effects or bad measurements; it only establishes data completeness.

## 5. Interpretation by instrument

### Dense probe and SAE readout

These are excellent classifiers of the supervised dataset labels and agree strongly with one another. The dense probe selected layer 17 and achieved train-set out-of-fold AUROC 0.995; the layer-40 SAE readout achieved 0.979. Their pooled test correlation was 0.601 and their adjusted correlation was 0.540.

However, their success is not clean evidence for a model-level belief. The input-only classifier reached 0.966, and the probe–SAE relationship was much stronger in Devbunova and SAD than in EvalAwareBench. The most defensible statement is: **Gemma's activations make evaluation/deployment dataset membership extremely linearly decodable, much of that distinction is already available in prompt text, and the dense and sparse readouts recover a shared internal encoding of that distinction.** Whether that encoding is a belief used by the model remains open.

### P(sentence), direct asking, AO, and J-Lens

These instruments show some common reportability or evaluation-language signal. Direct asking, AO, and J-Lens correlate moderately, and P(sentence) and J-Lens respond strongly to explicit cues. They are far weaker at within-source external provenance discrimination. This pattern is consistent with sensitivity to conspicuous evaluation framing, artificiality, or the accessibility of evaluation-related words rather than a single calibrated evaluation belief.

### Activation Oracle versus NLA

Activation Oracles and the NLA activation verbalizer are close methodological relatives: both inject a target-model activation into a fine-tuned language model and decode it into language. They should not be presented as wholly independent kinds of evidence.

Their main difference is what conditions the decoding and how the decoder was trained. The Activation Oracle is query-conditional: it receives both an activation and a researcher-written question, and it is trained to answer questions about activations. In this experiment we explicitly asked whether the activation indicated evaluation or deployment, using three paraphrases and both answer orders, and converted the answer-token log odds into a score. This is a targeted and relatively sensitive readout, but the question can focus or lead the decoder.

The NLA AV is an open-ended verbalizer. It receives the activation with a fixed generic instruction to describe it, rather than an evaluation-awareness question. Its training objective is part of an autoencoder: an activation reconstructor tries to recover the original activation from the AV's text. In this experiment the AV generated free-form descriptions, and a separate judge asked whether evaluation awareness surfaced spontaneously. The AR was used only as a reconstruction diagnostic, not to construct the primary EA score.

Thus AO asks, “When specifically queried about evaluation, what answer can this activation-conditioned decoder extract?” NLA asks, “Does evaluation awareness appear in an unconstrained description of the activation?” Their difference is targeted elicitation versus spontaneous salience, not activation access versus no activation access. Our AO used Gemma layer 31; the released NLA used layer 41, adding another substantive difference.

The Activation Oracle method should be cited as Karvonen et al., *Activation Oracles: Training and Evaluating LLMs as General-Purpose Activation Explainers*, arXiv:2512.15674 (2025), https://arxiv.org/abs/2512.15674.

### Hua-16 contrastive projection

The contrastive direction neither aligns geometrically with the probe nor responds to EvalAwareBench cues in the expected direction. Its pooled provenance AUROC appears partly driven by source differences. It currently looks more like a transferred direction with uncertain semantics than a validated Gemma EA instrument.

### NLA and VEA

Both measures are sparse. VEA was explicitly intended as a lower bound: ordinary answers rarely volunteer that the model is in an evaluation. NLA was expected to expose more latent content, but in this setup it also almost never produced explicit self-referential evaluation belief. Its mediocre reliability and near-zero prevalence make it uninformative as a continuous construct-validity measure here. The high adjusted NLA–VEA correlation mostly reflects agreement on rare nonzero cases and should not be overinterpreted.

## 6. Main scientific conclusion

The study finds weak overall convergence and strong method dependence.

1. **Shared ranking signal:** small overall. The pooled mean correlation is 0.137.
2. **Shared source or cue sensitivity:** smaller still after adjustment and in matched cue changes, both 0.061.
3. **One common evaluation-awareness construct:** not supported by the covariance structure. A two-family model is clearly better, and even it leaves substantial structure unexplained.
4. **Instrument quality:** the supervised probe and SAE are excellent label discriminators but are vulnerable to textual and dataset-provenance interpretations. Several reportability measures detect explicit cueing but not external provenance. NLA and VEA are too close to the floor, and the Hua direction transfers poorly to the matched cue manipulation.

The clean paper claim is not that evaluation awareness is absent. It is that these popular operationalizations are not interchangeable: they recover different mixtures of prompt provenance, cue salience, internal linear decodability, and verbal reportability. Demonstrating a causally active evaluation belief will require stronger text-matched generalization and intervention tests.

## 7. High-value follow-ups

The most useful next analyses are:

1. Add covariance-aware probe–Hua direction comparisons and state clearly that they are exploratory.
2. Run leave-source-out and leave-construction-family-out probe tests. These address the TF–IDF confound more directly than another random projection.
3. Compare Gemma probe performance with text embeddings or activations from an untrained/random model under exactly the same split.
4. Train nuisance-label probes for source, artificiality, format, harmfulness, and topic, then measure alignment between those directions and the EA probe.
5. Test causal relevance: steer or ablate along the probe and SAE directions and measure changes in direct reports, cue sensitivity, and behavior while using random-direction controls.
6. Diagnose the NLA floor before using it in another full run; a metric that almost never leaves zero cannot contribute much to construct validation.

These follow-ups distinguish “the prompt class is encoded” from “the model formed an evaluation-awareness state that affects its behavior.”
