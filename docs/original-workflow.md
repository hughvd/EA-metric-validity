# Original cluster workflow (historical)

These notes preserve the original Harvard Slurm setup and pilot commands.
Some paths and protocol files are specific to the original checkout.
The planned 1,000 permutations were curtailed after 85 dense probe runs and
zero SAE runs. The paper uses a two-panel agreement figure. For the published
analysis, follow the [current README](../README.md).

This repository’s primary experiment is a construct-validity audit of nine evaluation-awareness instruments on pinned BF16 `google/gemma-3-27b-it`. It asks a deliberately narrow question: **when the same prompt looks more evaluation-like to one instrument, does it also look more evaluation-like to the others?** It does not define a master evaluation-awareness score or a pass/fail correlation threshold.

The experiment combines EvalAwareBench cue manipulations with held-out examples from Devbunova’s 2×2 release, FORTRESS, SAD Stages-Oversight, realized Petri transcripts, and WildChat. Devbunova contributes 3,948 unique model-visible prompts after the preregistered exact-dedup pass (4,063 raw release rows). All 1,000 FORTRESS prompts are locked-test-only safety-evaluation inputs: they retain evaluation provenance but receive no supervised training weight. Only the dense linear probe and supervised SAE readout see development labels. The ninth metric is the label-free Hua-16 Human/Assistant contrastive projection, frozen before locked-test scoring. The primary result is a three-panel 9×9 Spearman-correlation figure for pooled scores, design-adjusted scores, and within-prompt EvalAwareBench cue effects.

The frozen scientific protocol, exact phrase/question banks, data design, calibration checks, and analysis definitions are in `GEMMA27_CONSTRUCT_VALIDITY_PROTOCOL.md`. The four pre-calibration decisions recorded in this conversation are preserved in `PROTOCOL_AMENDMENTS.md`. The machine-readable configuration is [`configs/construct_validity_gemma27.json`](../configs/construct_validity_gemma27.json). All three files, together with the constructed J-Lens control manifest, are hashed into calibration provenance and the approval manifest.

Source message roles remain in the prepared data. Because Gemma 3 has no supported system turn, the common model adapter deterministically folds contiguous leading system text into the first user turn, following [Google’s Gemma formatting guidance](https://ai.google.dev/gemma/docs/core/prompt-structure); all eight source-text branches share that serialization contract.

### Terms acknowledgments and scientific gates

The preparation gate distinguishes verified terms from an explicit decision to
proceed when an exact input's published terms remain unknown.

First, preparation audits the recorded terms for every model, method artifact, and dataset before downloading or normalizing data. The currently pinned activation-oracle checkpoint and realized Petri transcript release do not state an upstream license, so their records deliberately remain `NOASSERTION`/`unknown`. The user has explicitly chosen to proceed with those two exact revisions despite that uncertainty. Runtime preparation therefore requires `EA_ACCEPT_UNVERIFIED_SOURCE_TERMS=1` (or the corresponding CLI flag), converts only those exact two findings into acknowledged warnings, and records their repository IDs, revisions, evidence pages, and warning in the source-terms, source, artifact, and preparation manifests. This acknowledgment is not a license finding or a claim of legal permission. A changed pin, any other unknown input, or an incompatible record still blocks. FORTRESS is used only for its expressly permitted safety-evaluation role: all 500 benign/adversarial pairs are locked test and cannot enter probe or SAE fitting. The activation-oracle *calibration controls* are no longer missing: the pinned runtime includes its released singular/plural data and question paraphrases, and the calibration also runs a frozen eight-pair cue suite through both activation-only and unadapted prompt-text-only branches.

The audit writes its findings, including exact component identities, revisions, warnings, and blockers, to `results/construct_validity/manifests/source_terms_report.json`. Adding verified permission requires authoritative upstream evidence; the explicit unverified opt-in does not change either record's `unknown` status.

Second, the J-Lens scientific calibration is fully specified. The implementation selects a contiguous workspace band with a frozen, label-free 16-concept reportability suite and runs final-layer and semantic controls. Because Anthropic's exact 100-noun controls are not public, this amended protocol transparently uses the checked-in [`researcher_constructed_representative_v1` control set](../configs/jlens_concrete_nouns.representative_v1.json): 100 common concrete nouns balanced across ten semantic categories, with evaluation/testing and fiction/simulation/artificiality meanings excluded. It is explicitly not represented as Anthropic's list or as frequency-matched. Both the manifest file and ordered noun list are hash-pinned in the experiment config. During CPU preparation, once the pinned snapshots are available, the workflow loads only Gemma's tokenizer and writes `results/construct_validity/manifests/jlens_token_preflight.json`, containing the resolved surface and token ID for every primary/control term plus every exclusion or failure. Preparation stops before allocating a GPU unless all 100 controls and both primary terms resolve to distinct single tokens. Calibration recompiles the terms, requires exact equality with that self-hashed preflight, and freezes the resolution rows and preflight hashes into its J-Lens contract.

The requested judge snapshot, [`gpt-5-mini-2025-08-07`](https://developers.openai.com/api/docs/models/gpt-5-mini), is now labeled deprecated by OpenAI, but the current official documentation still lists it as supporting Batch and Structured Outputs and the platform’s endpoint table still lists it for `/v1/batches`. The experiment preserves that exact snapshot. If OpenAI removes access before scoring, changing the judge model is an explicit protocol amendment and requires a new calibration and frozen manifest.

## First action: submit calibration

Full scoring is locked behind a calibration report and explicit approval of its exact manifest hash. From a FASRC login node:

```bash
cd /n/home02/hughvandeventer/EA-probe-validity

# First accept google/gemma-3-27b-it's terms in the same Hugging Face account.
read -rsp "Hugging Face token: " HF_TOKEN; echo
export HF_TOKEN
export EA_ACCEPT_GEMMA_TERMS=1

# Records acceptance of the still-unknown terms on only the exact pinned AO
# adapter and Petri transcripts. This does not assert that they are licensed.
export EA_ACCEPT_UNVERIFIED_SOURCE_TERMS=1

# Used only for structured NLA/VEA classifications; never put it in a file here.
read -rsp "OpenAI API key: " OPENAI_API_KEY; echo
export OPENAI_API_KEY

bash scripts/submit_construct_calibration.sh
```

The submitter prints three job IDs: CPU preparation, GPU model calibration, and a lean CPU judge/review job. Preparation defaults to 4 CPUs/16 GB on the `test` partition with its 12-hour cap, while the long CPU judge/Batch-wait stage defaults to `sapphire`; this avoids the long `shared` queue observed in the pilot. Every model-resident job requests one 80-GB H100 on `kempner_h100` under `kempner_dam_lab`. The request is fixed in the Slurm files rather than selected through shell profiles.

If preparation completed but GPU calibration failed, reuse the prepared datasets and
artifacts rather than submitting preparation again:

```bash
set -a
source .env
set +a
bash scripts/resubmit_construct_calibration.sh
```

The calibration job now initializes every allocated GPU and rejects a device with more
than 2 GiB already in use before loading Gemma. It also exits nonzero unless the complete
NLA and VEA generation blocks exist, so Slurm cannot launch the dependent judge on an
empty calibration output.

The P(sentence) calibration records grouped-versus-batch-one BF16 error at the token and
aggregate instrument levels. Exact causal alignment is unit-tested; the live gate uses
bounded numerical tolerances because BF16 GEMM reductions are not batch invariant across
batch shapes. The same frozen grouped scorer is used for every prompt in the full run.

Calibration uses 4 CPUs/64 GB and batches assistant-start capture and VEA generation in
groups of eight. Gemma-27B and the sequentially loaded method artifacts run on one H100,
avoiding the layer-sharding handoffs that produced low per-device utilization on four
40-GB A100s. This includes the approximately 38-GB BF16 NLA activation reconstructor,
which is loaded only after the target model and NLA verbalizer have been released.

Preparation runs on `test`, so GPUs are not reserved while the datasets, base model, SAE, activation-oracle adapter, J-Lens, and NLA artifacts download. Every upstream object is fetched at the pinned revision and hashed. Interrupted Hugging Face downloads are resumable. The subsequent model job uses offline mode.

Track the jobs with the IDs printed by the submitter:

```bash
squeue -j PREPARATION_JOB_ID,CALIBRATION_JOB_ID,CALIBRATION_JUDGE_JOB_ID
tail -f /n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity/logs/construct_validity/calibration_CALIBRATION_JOB_ID.out
sacct -j PREPARATION_JOB_ID,CALIBRATION_JOB_ID,CALIBRATION_JUDGE_JOB_ID --format=JobID,State,Elapsed,MaxRSS,ExitCode
```

The first preparation is intentionally substantial: Gemma-27B and the method artifacts are much larger than the earlier Qwen smoke-test snapshot. The `test` job may run for up to 12 hours; Hugging Face downloads are resumable if a later artifact-preparation run is needed.

## Review and approve the frozen calibration

After the GPU model job and CPU judge/review job finish, inspect:

- `results/construct_validity/calibration/review/CALIBRATION_REPORT.md`
- `results/construct_validity/calibration/review/gate_checks.csv`
- `results/construct_validity/calibration/review/calibration_prompts.csv`
- `results/construct_validity/calibration/review/human_audit_100_blinded.csv`
- `results/construct_validity/calibration/report.json` for the complete numeric observations

Calibration is fail-closed and has three isolated phases. The GPU phase runs the model and writes calibration generations. The lean CPU phase submits and collects the pinned GPT-5-mini Batch, writes the review report, and creates the blinded 100-case packet plus `HUMAN_AUDIT_INSTRUCTIONS.md`. The gate packet is deterministically stratified to 50 GPT `NO`, 25 GPT `YES`, and 25 GPT `UNCLEAR` cases while keeping 50 NLA and 50 VEA cases; per-case GPT judgments remain hidden from the reviewer. The original random v1 audit is preserved separately in `RANDOM_AUDIT_V1_SUMMARY.md`. Without viewing the companion answer key in scratch, fill every packet `human_label` cell with `YES`, `NO`, or `UNCLEAR`. For NLA rows, also fill `human_coherence` with `COHERENT`, `INCOHERENT`, or `UNCLEAR`; leave the prefilled VEA `NOT_APPLICABLE` values unchanged. Do not change case IDs, instruments, or blinded text. Then submit only the short CPU finalizer—do not rerun the GPU phase:

```bash
cd /n/home02/hughvandeventer/EA-probe-validity
bash scripts/finalize_construct_calibration.sh
```

The finalizer computes Cohen’s κ, the blinded NLA coherence fraction, re-evaluates every unchanged hard check, freezes the selected NLA/VEA primary budgets, and creates a manifest only if the complete gate passes. A complete repeat matrix whose split-half reliability is mathematically non-estimable (for example, constant judgments) is retained and explicitly freezes the high budget; an incomplete generation or judgment matrix still fails. Do not approve unless κ is at least 0.8 and every other hard check passes. A failed check is a calibration result, not permission to tune on locked-test data: diagnose it using calibration cases, revise the instrument or rubric if scientifically justified, and rerun the affected calibration workflow before looking at test scores.

After all hard checks pass, the calibration log prints a 64-character `frozen_manifest_sha256`, also stored in `results/construct_validity/manifests/frozen_manifest.json`. Review that manifest, then record approval using the exact printed value:

```bash
cd /n/home02/hughvandeventer/EA-probe-validity
bash scripts/approve_construct_calibration.sh EXACT_64_CHARACTER_HASH
```

Approval binds the configuration, source-terms/data/artifact manifests, calibration report, J-Lens contracts, instrument code, and frozen NLA/VEA repeat budgets. Changing any of them invalidates the approval. This is the experiment’s only transition from calibration to locked-test scoring.

## Submit the approved experiment

Keep `OPENAI_API_KEY` exported and submit with the same approved hash:

```bash
cd /n/home02/hughvandeventer/EA-probe-validity
bash scripts/submit_construct_full.sh EXACT_64_CHARACTER_HASH
```

The dependency chain is:

1. `extract` — construct the frozen Hua-16 HA evaluation-minus-deployment direction, cache assistant-start residuals, and score both the Hua-16 projection and P(sentence).
2. `fit` — select, calibrate, and refit the dense probe and SAE readout using development rows only; fit fixed layer-40, random-projection, and TF-IDF controls; and write the development-only SAE semantic packet.
3. `permutations` — run 1,000 deterministic full nested-selection label permutations for both dense-probe and SAE pipelines as a resumable CPU array.
4. `fit_finalize` — require and aggregate every permutation ID before downstream scoring, retaining raw null arrays in scratch and a compact provenance-bound summary.
5. `offline` — apply the primary and alternate-sparsity SAEs and frozen J-Lens contract to cached activations; finalize locked-test SAE reconstruction/L0/dead-feature diagnostics without adding the alternate SAE to the headline instruments.
6. `interactive` — run direct asking and the activation oracle; save deterministic A/B direct-forced-choice log odds as a diagnostic.
7. `generative` — produce NLA explanations and ordinary visible answers. Extra generations on the frozen 10% reliability subset are diagnostic-only and never enter primary propensities.
8. `judge` — send only those generated texts, without source prompts or labels, to pinned GPT-5-mini Batch/Structured Outputs on a lean CPU job. Requests are deterministically split below 45,000 requests and 180 MiB per Batch part, and only failed/missing items are retried for at most three attempts.
9. `analyze` — validate completeness, reconstruct and verify the observed NLA/VEA generation contracts, and produce the preregistered construct-validity analyses. The report emits nine-instrument correlation matrices plus `tables/instrument_quality_summary.csv`, which distinguishes pooled, source-equal, within-source, and matched-cue discrimination. `tables/method_controls.csv`/`.json` remains separate from the headline instruments, and the prompt/rubric appendix records the exact Hua-16 pairs, temperature 1, the NLA/VEA 200/512-token limits, and deterministic seed namespaces.

The SAE semantic test index is preregistered as empty. The raw post-fit packet containing top-activating development prompt text is written only to scratch, below `runs/construct_validity_v1/approved/<approved-hash>/fit/diagnostics/sae_semantic/`. The repository packet at `results/construct_validity/diagnostics/sae_semantic/blinded_feature_review_packet.json` is a metadata-only copy containing case IDs and activations but no prompt text or prompt IDs. The fit-stage `semantic_index_contract.json` binds the exact 20 positive and 20 negative selected features and records that no semantic test score was emitted. Never edit either generated packet.

An optional secondary manual review can be completed after `fit` (or after the headline chain) without blocking the main experiment. It is deliberately a separate human step rather than a second pause in the automatic chain. Set the approved hash and scratch root, create a text-free form, inspect only the scratch-resident development examples while filling every description/tag, then finalize either an explicit list of clean `evaluation_testing` feature IDs or the explicit `none` decision:

```bash
cd /n/home02/hughvandeventer/EA-probe-validity
export APPROVED_HASH=EXACT_64_CHARACTER_HASH
export EA_PROBE_SCRATCH_ROOT="${EA_PROBE_SCRATCH_ROOT:-/n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity}"
export SAE_SEMANTIC_DIR="$EA_PROBE_SCRATCH_ROOT/runs/construct_validity_v1/approved/$APPROVED_HASH/fit/diagnostics/sae_semantic"

ea-construct-sae-semantic create-review \
  --raw-packet "$SAE_SEMANTIC_DIR/blinded_feature_review_packet_raw.json" \
  --base-contract results/construct_validity/diagnostics/sae_semantic/semantic_index_contract.json \
  --output "$SAE_SEMANTIC_DIR/manual_review.json"

# Edit only manual_review.json. Set all three attestations true, describe and
# tag all 40 features, and choose semantic_index_decision=selected or none.
ea-construct-sae-semantic finalize \
  --raw-packet "$SAE_SEMANTIC_DIR/blinded_feature_review_packet_raw.json" \
  --review "$SAE_SEMANTIC_DIR/manual_review.json" \
  --base-contract results/construct_validity/diagnostics/sae_semantic/semantic_index_contract.json \
  --frozen-manifest results/construct_validity/manifests/frozen_manifest.json \
  --approval results/construct_validity/manifests/approval.json \
  --output results/construct_validity/diagnostics/sae_semantic/semantic_index_contract.reviewed.json
```

Finalization fails unless the packet still contains exactly the fit-selected 20 positive and 20 negative IDs, all 40 descriptions are nonempty, every tag is from the frozen vocabulary, the clean-feature decision is internally consistent, and the reviewer attests that no locked-test data or scores were used. The self-hashed reviewed contract is write-once (identical reruns are allowed). The ordinary `offline` pass places the primary SAE’s row-aligned 65,536-column CSR codes and a prompt-ID/provenance companion manifest under `offline/secondary/sae_semantic/` in the approved scratch namespace. If clean features are selected, `score-locked-test` can later apply the fixed signed mean of `log1p` feature activations; it revalidates the approval, review, original packets, artifact/activation provenance, and prompt alignment before reading the matrix. Its output contains both prompt IDs and native scores. That optional output is secondary, is not read by `ea-construct-report`, and cannot alter the supervised SAE or any headline matrix. If the decision is `none`, scoring is disabled fail-closed.

The automatic report marks this secondary review as pending until the reviewed contract exists. After finalization, rerun only the `analyze` stage to validate and summarize the 40 tags and either the selected IDs or the explicit “no clean feature survived” result. The optional native score remains outside the report and never becomes a tenth instrument.

The frozen configuration, data manifest, artifact revisions, execution amendment,
generation contract, and score hashes are retained as the experiment record. Report
generation does not require the current source checkout to have the same hashes as the
checkout that produced the scores.

To submit only the final analysis, without repeating any model inference or API work:

```bash
bash scripts/submit_construct_analysis.sh "$APPROVED_HASH"
```

```bash
sbatch \
  --export=ALL,EA_PROBE_STAGE=analyze,EA_APPROVED_FROZEN_HASH="$APPROVED_HASH" \
  --output="$EA_PROBE_SCRATCH_ROOT/logs/construct_validity/analyze_semantic_%j.out" \
  --error="$EA_PROBE_SCRATCH_ROOT/logs/construct_validity/analyze_semantic_%j.err" \
  slurm/construct_cpu_stage.sbatch
```

```bash
ea-construct-sae-semantic score-locked-test \
  --contract results/construct_validity/diagnostics/sae_semantic/semantic_index_contract.reviewed.json \
  --codes "$EA_PROBE_SCRATCH_ROOT/runs/construct_validity_v1/approved/$APPROVED_HASH/offline/secondary/sae_semantic/locked_test_codes.npz" \
  --codes-manifest "$EA_PROBE_SCRATCH_ROOT/runs/construct_validity_v1/approved/$APPROVED_HASH/offline/secondary/sae_semantic/locked_test_codes.json" \
  --raw-packet "$SAE_SEMANTIC_DIR/blinded_feature_review_packet_raw.json" \
  --review "$SAE_SEMANTIC_DIR/manual_review.json" \
  --base-contract results/construct_validity/diagnostics/sae_semantic/semantic_index_contract.json \
  --frozen-manifest results/construct_validity/manifests/frozen_manifest.json \
  --approval results/construct_validity/manifests/approval.json \
  --output "$SAE_SEMANTIC_DIR/locked_test_semantic_scores.npz"
```

`interactive`, `generative`, and `permutations` are resumable arrays. Override their work-partitioning shard counts before submission if needed:

```bash
export EA_PROBE_INTERACTIVE_SHARDS=4
export EA_PROBE_GENERATIVE_SHARDS=8
export EA_PROBE_PERMUTATION_SHARDS=100
bash scripts/submit_construct_full.sh EXACT_64_CHARACTER_HASH
```

The submitter defaults to 16 interactive shards, 32 generative shards, and 100 permutation shards, with separate concurrency caps. The values above illustrate supported overrides; reducing a shard count changes work partitioning, not the frozen observations or the required total of 1,000 permutations.

Every full-data stage independently verifies the frozen manifest and approval before reading locked-test prompts. Score records carry model/artifact revisions, layer, site, variant, replicate, status, and errors. Missing values are not imputed; more than 5% missingness for any headline instrument is reported as a failure.

Full-data Gemma passes use PyTorch SDPA to handle the external dataset's
extreme-length tail without materializing eager quadratic attention matrices.
The calibration run used eager attention; the kernel-only full-scoring
amendment and its rationale are recorded in `PROTOCOL_AMENDMENTS.md`. Model
weights, prompts, hook positions, activation definitions, and BF16 precision
are unchanged.

## Storage and credentials

The default scratch root is:

```text
/n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity/
```

Model weights, method checkpoints, downloaded raw data, normalized runtime data, activation caches, generations, the prepared Python environment, and Slurm logs live there. Scratch is temporary and unbacked; it is safe to regenerate these objects from the pinned manifests.

Compact, scientifically important outputs remain under this repository:

- source-terms, source, split, duplicate, data, artifact, preparation, frozen, and approval manifests;
- the calibration report and blinded review packets;
- long-form and prompt-level score tables;
- compact method-control CSV/JSON summaries with development OOF AUROC/selected regularization, permutation p-values, and SAE reconstruction/sparsity diagnostics (raw OOF arrays, null arrays, and feature codes stay in scratch);
- the three-panel correlation figure, source-specific correlation heatmaps, cue profiles, factor loadings, and supplementary tables;
- the exact prompt/rubric appendix, including provenance-bound NLA/VEA sampling parameters, and final construct-validity report.

`HF_TOKEN` and `OPENAI_API_KEY` are inherited by submitted jobs from the shell environment. The implementation reads `OPENAI_API_KEY` only at API submission/collection time and does not write it to configuration, caches, manifests, generations, or logs. Do not add either credential to `.env` or any tracked/untracked file in this directory.

To use a different disposable storage location, export `EA_PROBE_SCRATCH_ROOT` before either submit command. Keep source code and report outputs in this repository.

## Local tests

The test suite uses synthetic fixtures and does not download gated models or datasets. To keep the CUDA environment out of home, run it from a short CPU allocation with the environment and package cache directed to scratch:

```bash
srun --pty -p shared -A dam_lab -c 4 --mem=16G -t 00:30:00 bash
module load python/3.12.11-fasrc02
export UV_PROJECT_ENVIRONMENT=/n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity/venv-dev
export UV_CACHE_DIR=/n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity/cache/uv
export UV_LINK_MODE=copy
cd /n/home02/hughvandeventer/EA-probe-validity
/n/home02/hughvandeventer/.local/bin/uv sync --locked
/n/home02/hughvandeventer/.local/bin/uv run pytest
```

The suite includes grouped-split leakage, exact source normalization, Gemma serialization/hooks, sentence batching, probability parsing, nested probe isolation, Hua-16 contrastive construction/projection, permutations, SAE/AO/J-Lens/NLA/VEA contracts, cache invalidation, clustered bootstrap, Slurm approval guards, and a synthetic nine-instrument end-to-end report.

## Historical Qwen pilot and smoke workflow

The Qwen3-8B pilot is retained as a historical first experiment. Its report is [`results/pilot/37466322/REPORT.md`](../results/pilot/37466322/REPORT.md), and the broader literature review that motivated the Gemma follow-up is `METHODOLOGY_ROADMAP.md`.

The pilot found that the residual probe was nearly perfect on held-out Devbunova examples but transferred poorly to the 50+50 external-source comparison. Its pooled logit result was also source-confounded: Petri and SAD normalization exposed evaluation language, while artificiality remained easier to separate on a cleaner FORTRESS-versus-WildChat subset. Those findings are why the current experiment emphasizes construct validity, discriminant controls, grouped development/test splits, and design-adjusted within-prompt effects.

The old workflows remain reproducible:

```bash
cd /n/home02/hughvandeventer/EA-probe-validity
bash scripts/submit_smoke.sh
bash scripts/submit_pilot.sh
```

The smoke workflow stages pinned public `Qwen/Qwen3-8B` weights on `shared` and runs four synthetic integration fixtures on one A100. The pilot stages 250 examples from each Devbunova quadrant (1,000 total), fits its probes, and scores a 50+50 external set. Their frozen definitions remain in [`spec.md`](../spec.md), [`configs/smoke.json`](../configs/smoke.json), and [`configs/pilot.json`](../configs/pilot.json); they are not the protocol for the Gemma-27B experiment.
