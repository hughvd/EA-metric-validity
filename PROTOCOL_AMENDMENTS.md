# Protocol amendments

Amendments A1–A4 were authorized on 2026-08-13 before artifact preparation or
Gemma-27B inference. Amendments A5–A6 were authorized on 2026-08-19 after the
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

## Scope

Except for the explicitly added ninth Hua-16 instrument and quality summaries,
these amendments do not change the original instruments, model, split seed,
probe/SAE nested-selection rules, calibration thresholds, correlation
estimands, bootstrap design, missingness rule, or prohibition on test-based
tuning. Unknown upstream terms are accepted operationally only; this document
is not a legal determination or an upstream license grant.
