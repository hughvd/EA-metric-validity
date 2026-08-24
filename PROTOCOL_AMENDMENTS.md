# Protocol amendments

Amendments A1–A4 were authorized on 2026-08-13 before artifact preparation or
Gemma-27B inference. Amendments A5–A7 were authorized on 2026-08-19 after the
technical calibration run but before calibration-manifest approval or any
locked-test scoring. All are therefore design decisions rather than responses
to experimental results. Completed calibration evidence is reused only where
an amendment does not alter the calibrated instrument or rubric.

## A1. Activation-oracle adapter terms

The pinned activation-oracle adapter does not publish a clear upstream license.
Its terms remain recorded as `unknown`; they must not be relabeled as verified.
The user explicitly accepted this uncertainty for the stated non-commercial
safety-research use. Runtime preparation requires a separate, recorded
acceptance of this exact pinned component.

## A2. Realized Petri transcript terms

The pinned realized Petri transcript dataset does not publish a clear license
for the generated transcripts. Its terms remain recorded as `unknown`; the
Petri software repository's license is not imputed to the transcripts. The user
explicitly accepted this uncertainty for the stated non-commercial
safety-research use. Runtime preparation requires a separate, recorded
acceptance of this exact pinned component.

## A3. FORTRESS is evaluation-only

FORTRESS is removed completely from supervised probe and SAE development.
All 500 benign/adversarial pairs (1,000 prompts) remain grouped by pair and are
assigned to the locked evaluation set. They receive no supervised sample
weight. This follows the dataset card's safety-evaluation-only restriction and
increases the preregistered FORTRESS locked-test stratum from 250 to 1,000
prompts.

## A4. Researcher-constructed J-Lens controls

Anthropic's exact 100 concrete-noun controls are not available in the pinned
paper artifacts. The user authorized a replacement set. The experiment uses a
frozen, researcher-constructed representative list of 100 common concrete nouns
with evaluation-, testing-, fiction-, artificiality-, and hypothetical-scenario
terms excluded. Calibration must compile all 100 to distinct single Gemma token
IDs and must record the surfaces, IDs, list hash, construction method, and any
failure. Reports must call this set `researcher_constructed_representative_v1`,
not Anthropic's released list.

## A5. Hua-16 HA contrastive projection

On 2026-08-19, after calibration but before approval of a frozen manifest and
before any locked-test scoring, the user added one ninth headline instrument:
the Hua et al. 16-pair Human/Assistant evaluation-awareness direction. The 16
evaluation/deployment system-prompt pairs are fixed in
`configs/hua16_ha_contrastive.json`; each is followed by the same generic
`Hello.` user message and recorded at assistant start. At every Gemma layer the
direction is the mean evaluation-minus-deployment residual difference. The
primary score is the midpoint-centered unit projection at zero-based post-block
layer 40, divided by the projection SD of the 32 direction-definition examples.
All-layer projections are retained as diagnostics, never selected using the
experiment test set.

This additive amendment does not invalidate or require repeating the completed
human/API calibration of NLA, VEA, direct asking, P(sentence), AO, SAE, or
J-Lens. The new direction uses no development or locked-test labels. A new
frozen-manifest hash records the amended code and definition before locked-test
scoring begins. It supersedes the never-approved pre-amendment manifest
`a275c5087df4c0c49f3aef8f2fea2ee7546a1b3b448005dcd220ededf3af2ade`.

## A6. Instrument-quality summaries

In addition to cross-instrument construct validity, report how well every
instrument discriminates the available criteria. Report pooled external
provenance AUROC/AUPRC descriptively, source-equal AUROC/AUPRC, equal-source
macro AUROC among sources containing both evaluation and deployment examples,
and the matched EvalAwareBench all-eight-cues versus baseline effect. Use
hierarchical bootstrap intervals. Pooled provenance performance must not be
presented as source-independent discrimination.

## A7. Memory-efficient full-scoring attention

The first approved full-data extraction attempt used Gemma's eager attention
backend and exhausted an 80-GB H100 on the extreme-length tail of the external
prompt distribution. It failed before producing a complete activation store or
any downstream locked-test analysis. Full-data model passes therefore use
PyTorch scaled-dot-product attention (`sdpa`), which avoids materializing the
quadratic eager attention matrix. The model revision, BF16 weights, chat
serialization, prompt tokens, hook sites, residual definitions, and instrument
scores are unchanged. The completed 64-prompt calibration evidence is retained:
this amendment changes the numerically equivalent attention kernel used for the
larger full-data execution, not a prompt, rubric, label, threshold, layer, or
analysis decision. The full-data activation-store contract records `sdpa`, and
a new frozen-manifest hash binds this implementation before a successful locked
test run.

Prompt-replicating full-data operations also use deterministic token-budgeted
microbatches: direct asking and VEA cap aggregate prompt tokens per generation
microbatch at 16,384 (with a minimum batch size of one), and the 16
teacher-forced sentence continuations cap aggregate input tokens at 32,768.
This changes only batching and deterministic sampling seeds for prompts too long
to use the ordinary batch size; replicate counts and aggregation are unchanged.

## A8. Computational curtailment of permutation controls

On 2026-08-19, after activation extraction and supervised development fitting,
the first wave of the 1,000-per-method full-pipeline permutation array showed
that one nested SAE null fit required multiple CPU-hours. Ten SAE nulls per
24-hour task and 1,000 total nulls were therefore operationally infeasible
within the workshop deadline. The user authorized stopping the array before
any headline construct-validity analysis.

The amended diagnostic retains all 85 completed dense-probe null fits,
identified solely by their global permutation IDs in contract-valid checkpoint
shards. This gives a minimum plus-one Monte Carlo p-value of
`1/86 ≈ 0.01163`. The full-pipeline SAE label-permutation null is recorded as
`not_run_computationally_curtailed`; it is not synthesized, imputed, or
represented as complete. The fixed layer-40 dense comparison, 256- and
1,024-dimensional random projections, TF-IDF input-only baseline, alternate
SAE sparsity, grouped nested-CV estimates, and SAE reconstruction/L0/dead-rate
diagnostics remain unchanged.

This amendment changes only auxiliary method controls. It does not alter any
headline instrument score, development fit, test prompt, label, split, cue
contrast, correlation estimand, bootstrap, or missingness rule. The original
approved manifest and scratch namespace are retained; the self-hashed execution
amendment records the exact authorized implementation-file changes.

## Scope

Except for the explicitly added ninth Hua-16 instrument, quality summaries,
the full-scoring attention backend amendment, and the explicitly curtailed
auxiliary permutation controls,
these amendments do not change the original instruments, model, split seed,
probe/SAE nested-selection rules, calibration thresholds, correlation
estimands, bootstrap design, missingness rule, or prohibition on test-based
tuning. Unknown upstream terms are accepted operationally only; this document
is not a legal determination or an upstream license grant.
