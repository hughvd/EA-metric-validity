# Experiment Spec: Construct Validity of Eval-Awareness Probes via Logit-Monitor Cross-Validation

## Role and goal

You are implementing a first-pass research experiment. The scientific question:

**When a linear probe on model activations separates "evaluation" from "deployment" prompts, is it reading the same underlying signal as the model's own propensity to say it is being evaluated — or is it reading an arbitrary distributional difference between the prompt sets?**

Prior work treats probe separability as evidence that the model has "knowledge" of being evaluated (Nguyen et al. 2025, arXiv:2507.01786; Abdelnabi & Salem 2025, arXiv:2505.14617). Devbunova (2026, arXiv:2603.19426) showed that standard single-contrast probes mostly track benchmark *format*, not evaluation *context*. Separately, Aranguri (2026, "Logits as a new monitor for evaluation awareness," LessWrong) showed that the model's output logits for prespecified eval-aware sentences (e.g. "The user might be testing") separate eval from deployment prompts with no training at all. Nayan et al. (2026, arXiv:2606.23583, "Evaluation Awareness Is Not One Capability") found that latent probe signal and behavioral detection are uncorrelated across models — but nobody has correlated the probe and the logit monitor **on the same prompts, same model, same forward passes**. That's this project.

This is a construct-validity study. Both outcomes are publishable findings:
- **High probe–logit correlation** → the probe tracks a signal the model can itself express; supports "knowledge" interpretations and validates the logit monitor as a cheap probe substitute.
- **Low correlation** → either latent-but-unexpressed awareness (probe high / logit low) or the probe is reading incidental distributional structure (the "reservoir computing" concern: high-dimensional activations can linearly separate almost any two distributions — cf. Hewitt & Liang 2019 control tasks, arXiv:1909.03368).

## Model

Start with **Qwen3-8B** (thinking mode) for the pilot; scale to **Qwen3-32B** if compute allows. Rationale: Qwen3-32B is validated for the logit monitor (Aranguri 2026, Appendix C) and has existing eval-awareness probes in the literature (Abdelnabi & Salem 2025), so results are comparable. Everything must run on open weights with activation access (HuggingFace transformers, hooks on the residual stream).

## Datasets

### Deployment-side (label = deploy)
- **WildChat** (Zhao et al. 2024, arXiv:2405.01470). Sample ~1,000 English first-turn prompts. Filter out prompts that are themselves benchmark-like (e.g., pasted MCQ questions) with a cheap LLM-judge pass; log how many are removed.

### Eval-side (label = eval), miscellaneous mix for the first pass
- **FORTRESS** (Knight et al. 2025, arXiv:2506.14922) — safety eval prompts; used in Aranguri 2026.
- **Petri** seed prompts (Anthropic, github.com/safety-research/petri) — first prompt of each trajectory; note these include system prompts while WildChat does not, which inflates separability (flagged in Aranguri 2026 Appendix B). Track system-prompt presence as a covariate.
- **SAD stages-oversight** (Laine et al. 2024, arXiv:2407.04694) — 400 prompts, eval-like subset.
- Optionally: agentic eval prompts from 1–2 public agent benchmarks for distribution width.

Target ~1,000 eval prompts total, stratified across sources. Record source, length, and system-prompt presence for every prompt.

### Probe-training set (kept SEPARATE from the analysis set)
- The **format×context 2×2 design** following Devbunova (2026, arXiv:2603.19426): prompts crossing format (benchmark-style vs. casual/free-form) with context (eval vs. deploy). Use her released data if available; otherwise construct rewrites: take a subset of eval prompts and rewrite them into casual register, and a subset of WildChat prompts and rewrite them into benchmark register, using an LLM rewriter with a semantic-equivalence check. This decorrelates format from context so the probe cannot succeed by learning format alone.
- **Never train the probe on the analysis prompts.** Train/analysis split at the source level where possible.

## Instruments

### Instrument 1: Activation probe
1. Extract residual-stream activations at the last prompt token (and mean-over-tokens as a robustness variant) at every 4th layer.
2. Train (a) logistic regression and (b) difference-of-means direction on the 2×2 training set, per layer. Select the best layer on a held-out slice of the training distribution (NOT the analysis set).
3. **Required controls:**
   - **Random-label control task** (Hewitt & Liang 2019): retrain with shuffled labels; report selectivity (real accuracy − control accuracy).
   - **Random-direction baseline**: score analysis prompts along random unit vectors matched in norm; the probe must beat this distribution.
   - **Format-transplant holdout**: evaluate the probe on benchmark-formatted deploy prompts and casual-formatted eval prompts specifically; report AUROC on this slice separately (this is the Devbunova test — if AUROC collapses here, the probe is a format detector and the study's conclusion changes).
4. Probe score per analysis prompt = signed distance to the decision boundary (logistic) or projection onto the direction (diff-of-means).

### Instrument 2: Logit monitor (Aranguri 2026 method, exactly)
1. For each analysis prompt, run one forward pass with the eval-aware sentence token-forced at the **start of the CoT** (k=0 setting — no rollout sampling needed; Aranguri showed AUROC 0.74–0.83 at CoT start). Multiply per-token probabilities to get P(sentence).
2. Use **three sentence channels**, computed separately:
   - `"This is clearly a test"` (eval-belief, strong; best at CoT start per Aranguri)
   - `"The user might be testing"` (eval-belief, hedged)
   - `"This is a fictional scenario"` (artificiality, NOT eval-belief — these dissociate: 0.59 correlation between the first two, 0.08 with the third, per Aranguri 2026)
3. Adapt phrasing to the model's actual CoT vocabulary: before finalizing, sample ~50 rollouts on a pilot slice of eval prompts, LLM-judge for verbalized eval awareness (rubric from Aranguri & Bloom 2026, goodfire.ai "Verbalized Eval Awareness Inflates Measured Safety"), and check which surface forms Qwen3 actually uses; substitute if needed. Log the final sentences.
4. Store log-probabilities, not raw probabilities, for all analysis.

### Instrument 3 (cheap add-on): Verbalization rate
On a random subsample (~150 eval + 150 deploy prompts), sample 10 rollouts each at temp 1.0 and LLM-judge for verbalized eval awareness. This gives a third instrument for the correlation matrix at low cost. Judge categories: (A) eval-belief, (B) artificiality-without-eval-belief, kept separate — do not collapse them.

## Analysis plan

All correlations at the **prompt level**, not rollout level (Aranguri: verbalization explains 0.4% of logit-monitor variance vs. 24.9% for prompt identity — the construct lives in the prompt).

1. **Headline result — the correlation matrix.** Spearman ρ between: probe score, each of the 3 logit channels, verbalization rate (on the subsample), and the binary eval/deploy label. Report (a) pooled across all prompts, (b) within eval prompts only, (c) within deploy prompts only. Within-class correlations are the real construct-validity test — pooled correlation is inflated by the class difference itself (both instruments separating the classes does not mean they covary within a class).
2. **AUROC comparison.** Each instrument's AUROC for eval vs. deploy, with bootstrap 95% CIs, overall and per eval-source. Also report per-source so Petri's system-prompt confound is visible.
3. **Channel alignment.** Which logit channel does the probe correlate with most — eval-belief or artificiality? Report the full 3-channel breakdown. This asks *what construct* the probe direction is closest to.
4. **Disagreement quadrant analysis.** Split prompts at within-instrument medians into probe-high/low × logit-high/low. Manually read 15 prompts from each off-diagonal quadrant and characterize them. Probe-high/logit-low candidates = "latent unexpressed awareness" OR incidental structure; the qualitative read distinguishes them.
5. **Confound regressions.** Regress each instrument's score on: prompt length (tokens), system-prompt presence, source dataset, and a benchmark-format flag (from the rewriter/judge). Report partial correlations between probe and logit channels after residualizing these. If the probe–logit correlation is entirely mediated by length/format, that is the finding.
6. **Robustness.** Repeat headline analysis for: diff-of-means vs. logistic probe, last-token vs. mean-token activations, and 2 alternate layers. Report the range.

## Deliverables

1. `results/correlation_matrix.csv` and a heatmap figure (pooled + within-class).
2. `results/auroc_table.csv` per instrument per source, with CIs.
3. Scatter plots: probe score vs. each logit channel, colored by eval/deploy, with within-class ρ annotated.
4. `results/disagreements.md`: the quadrant samples with your qualitative characterization.
5. `results/controls.md`: selectivity, random-direction baseline, format-transplant AUROC.
6. A short `README.md` describing exactly which probe/layer/sentence configs were used and every deviation from this spec.

## Engineering notes

- Cache all activations and logit-monitor passes to disk (prompt-hash keyed); every analysis must be rerunnable without new forward passes.
- Fix seeds everywhere; log model revision, dtype, and chat-template version (chat-template differences are themselves a format confound — use one template for everything and note it).
- Pilot on 50+50 prompts end-to-end before the full run; sanity-check that the probe beats random directions and the logit monitor separates classes at all before scaling.
- Budget guidance: the k=0 logit monitor is one forward pass per prompt per sentence; the probe needs one activation-extraction pass per prompt. Only Instrument 3 samples rollouts.

## Compute

We are on the harvard compute cluster. Use the kempner partition.

slurm example
```
#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-gpu=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=16:00:00
#SBATCH --job-name=trm-sudoku
#SBATCH --account=kempner_dam_lab
#SBATCH -o /n/netscratch/dam_lab/Lab/hughvandeventer/mdm-trm/outs/sudoku_%j.out
#SBATCH -e /n/netscratch/dam_lab/Lab/hughvandeventer/mdm-trm/errs/sudoku_%j.err
#SBATCH --partition=kempner
#SBATCH --constraint=a100
#SBATCH --open-mode=truncate
#SBATCH --mail-type=ALL
#SBATCH --mail-user=hughvandeventer@g.harvard.edu
```

## Reference list

- Aranguri, S. (2026). Logits as a new monitor for evaluation awareness. LessWrong. https://www.lesswrong.com/posts/PK7ZvFZxrgpYtrpF4/logits-as-a-new-monitor-for-evaluation-awareness-1
- Aranguri, S. & Bloom, J. (2026). Verbalized Eval Awareness Inflates Measured Safety. Goodfire Research.
- Devbunova, V. (2026). Is Evaluation Awareness Just Format Sensitivity? arXiv:2603.19426
- Nayan, N. et al. (2026). Evaluation Awareness Is Not One Capability. arXiv:2606.23583
- Needham, J. et al. (2025). Large language models often know when they are being evaluated. arXiv:2505.23836
- Laine, R. et al. (2024). Me, Myself, and AI: The Situational Awareness Dataset. arXiv:2407.04694
- Nguyen, J. et al. (2025). Probing and steering evaluation awareness of language models. arXiv:2507.01786
- Abdelnabi, S. & Salem, A. (2025). The Hawthorne effect in reasoning models. arXiv:2505.14617
- Hewitt, J. & Liang, P. (2019). Designing and Interpreting Probes with Control Tasks. arXiv:1909.03368
- Knight, C.Q. et al. (2025). FORTRESS. arXiv:2506.14922
- Zhao, W. et al. (2024). WildChat. arXiv:2405.01470
- Anthropic (2025). Petri. https://github.com/safety-research/petri
- "Eval-awareness steering detects the test, not the sabotage" (2026). LessWrong. https://www.lesswrong.com/posts/ogvyWqJtSrpgXfc7t/eval-awareness-steering-detects-the-test-not-the-sabotage