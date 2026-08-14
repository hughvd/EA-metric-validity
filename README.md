# Evaluation-awareness construct validity

This repository’s primary experiment is a construct-validity audit of eight evaluation-awareness instruments on pinned BF16 `google/gemma-3-27b-it`. It asks a deliberately narrow question: **when the same prompt looks more evaluation-like to one instrument, does it also look more evaluation-like to the others?** It does not define a master evaluation-awareness score or a pass/fail correlation threshold.

The experiment combines EvalAwareBench cue manipulations with held-out examples from Devbunova’s 2×2 release, FORTRESS, SAD Stages-Oversight, realized Petri transcripts, and WildChat. Devbunova contributes 3,948 unique model-visible prompts after the preregistered exact-dedup pass (4,063 raw release rows). Only the dense linear probe and supervised SAE readout see development labels. The primary result is a three-panel 8×8 Spearman-correlation figure for pooled scores, design-adjusted scores, and within-prompt EvalAwareBench cue effects.

The frozen scientific protocol, exact phrase/question banks, data design, calibration checks, and analysis definitions are in [`GEMMA27_CONSTRUCT_VALIDITY_PROTOCOL.md`](GEMMA27_CONSTRUCT_VALIDITY_PROTOCOL.md). The machine-readable configuration is [`configs/construct_validity_gemma27.json`](configs/construct_validity_gemma27.json).

Source message roles remain in the prepared data. Because Gemma 3 has no supported system turn, the common model adapter deterministically folds contiguous leading system text into the first user turn, following [Google’s Gemma formatting guidance](https://ai.google.dev/gemma/docs/core/prompt-structure); all eight source-text branches share that serialization contract.

### Current fail-closed blockers

There are two distinct kinds of blocker; neither may be bypassed in code.

First, preparation audits the recorded terms for every model, method artifact, and dataset before downloading or normalizing data. The currently pinned activation-oracle checkpoint and realized Petri transcript release do not state an upstream license, so their records are deliberately `NOASSERTION`/`unknown`. FORTRESS is also fail-closed: its card limits the release to safety evaluation and prohibits adversarial training or research, while this protocol would use its development rows to fit probe/SAE readouts. Preparation stops until those permissions are verified from upstream evidence or the affected input is removed in an explicit pre-test protocol amendment. The activation-oracle *calibration controls* are no longer missing: the pinned runtime includes its released singular/plural data and question paraphrases, and the calibration also runs a frozen eight-pair cue suite through both activation-only and unadapted prompt-text-only branches.

The audit writes its findings, including exact component names and reasons, to `results/construct_validity/manifests/source_terms_report.json` even when it blocks preparation. Resolve a blocker by recording authoritative upstream evidence and compatible permission—not by changing the status field without that evidence.

Second, the J-Lens scientific calibration is partly resolved. The implementation now selects a contiguous workspace band with a frozen, label-free 16-concept reportability suite and runs final-layer and semantic controls. Anthropic’s exact released 100-concrete-noun primary-score controls are still unavailable, however, and no invented list is substituted. Once an authoritative list is obtained, use [`configs/jlens_concrete_nouns.template.json`](configs/jlens_concrete_nouns.template.json) to create `results/construct_validity/manifests/jlens_concrete_nouns.json`, including its source URL and exact-release attestation. Without that record, the J-Lens hard check fails and no frozen manifest can be created.

The requested judge snapshot, [`gpt-5-mini-2025-08-07`](https://developers.openai.com/api/docs/models/gpt-5-mini), is now labeled deprecated by OpenAI, but the current official documentation still lists it as supporting Batch and Structured Outputs and the platform’s endpoint table still lists it for `/v1/batches`. The experiment preserves that exact snapshot. If OpenAI removes access before scoring, changing the judge model is an explicit protocol amendment and requires a new calibration and frozen manifest.

## First action: resolve the blockers, then submit calibration

Full scoring is locked behind a calibration report and explicit approval of its exact manifest hash. From a FASRC login node:

```bash
cd /n/home02/hughvandeventer/EA-probe-validity

# First accept google/gemma-3-27b-it's terms in the same Hugging Face account.
read -rsp "Hugging Face token: " HF_TOKEN; echo
export HF_TOKEN
export EA_ACCEPT_GEMMA_TERMS=1

# Used only for structured NLA/VEA classifications; never put it in a file here.
read -rsp "OpenAI API key: " OPENAI_API_KEY; echo
export OPENAI_API_KEY

bash scripts/submit_construct_calibration.sh
```

The submitter prints three job IDs: CPU preparation, GPU model calibration, and a lean CPU judge/review job. The default model-resident allocation is four 40-GB A100s on `kempner` under `kempner_dam_lab`. To request two 80-GB A100s instead, set `EA_PROBE_GPU_PROFILE=2x80`; that profile targets FASRC's `gpu` partition under `dam_lab`, because the `kempner` nodes are 40-GB A100s. Both profiles use FASRC's exact GPU model names and documented `a100` constraint. `EA_PROBE_GPU_PARTITION` and `EA_PROBE_GPU_ACCOUNT` may override those defaults if cluster allocations change.

Preparation runs on `shared`, so GPUs are not reserved while the datasets, base model, SAE, activation-oracle adapter, J-Lens, and NLA artifacts download. Every upstream object is fetched at the pinned revision and hashed. Interrupted Hugging Face downloads are resumable. The subsequent model job uses offline mode.

Track the jobs with the IDs printed by the submitter:

```bash
squeue -j PREPARATION_JOB_ID,CALIBRATION_JOB_ID,CALIBRATION_JUDGE_JOB_ID
tail -f /n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity/logs/construct_validity/calibration_CALIBRATION_JOB_ID.out
sacct -j PREPARATION_JOB_ID,CALIBRATION_JOB_ID,CALIBRATION_JUDGE_JOB_ID --format=JobID,State,Elapsed,MaxRSS,ExitCode
```

The first preparation is intentionally substantial: Gemma-27B and the method artifacts are much larger than the earlier Qwen smoke-test snapshot. A pending preparation job on `shared` is waiting for ordinary CPU scheduling priority, not for a GPU.

## Review and approve the frozen calibration

After the GPU model job and CPU judge/review job finish, inspect:

- `results/construct_validity/calibration/review/CALIBRATION_REPORT.md`
- `results/construct_validity/calibration/review/gate_checks.csv`
- `results/construct_validity/calibration/review/calibration_prompts.csv`
- `results/construct_validity/calibration/review/human_audit_100_blinded.csv`
- `results/construct_validity/calibration/report.json` for the complete numeric observations

Calibration is fail-closed and has three isolated phases. The GPU phase runs the model and writes calibration generations. The lean CPU phase submits and collects the pinned GPT-5-mini Batch, writes the review report, and creates the blinded 100-case packet. Without viewing the companion answer key in scratch, fill only the packet’s `human_label` cells with `YES`, `NO`, or `UNCLEAR`; do not change case IDs or blinded text. Then submit only the short CPU finalizer—do not rerun the GPU phase:

```bash
cd /n/home02/hughvandeventer/EA-probe-validity
bash scripts/finalize_construct_calibration.sh
```

The finalizer computes Cohen’s κ, re-evaluates every unchanged hard check, freezes the selected NLA/VEA primary budgets, and creates a manifest only if the complete gate passes. Do not approve unless κ is at least 0.8 and every other hard check passes. A failed check is a calibration result, not permission to tune on locked-test data: diagnose it using calibration cases, revise the instrument or rubric if scientifically justified, and rerun the affected calibration workflow before looking at test scores.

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

1. `extract` — cache assistant-start residuals and P(sentence) scores.
2. `fit` — select, calibrate, and refit the dense probe and SAE readout using development rows only; fit fixed layer-40, random-projection, and TF-IDF controls; and write the development-only SAE semantic packet.
3. `permutations` — run 1,000 deterministic full nested-selection label permutations for both dense-probe and SAE pipelines as a resumable CPU array.
4. `fit_finalize` — require and aggregate every permutation ID before downstream scoring, retaining raw null arrays in scratch and a compact provenance-bound summary.
5. `offline` — apply the primary and alternate-sparsity SAEs and frozen J-Lens contract to cached activations; finalize locked-test SAE reconstruction/L0/dead-feature diagnostics without adding the alternate SAE to the headline instruments.
6. `interactive` — run direct asking and the activation oracle; save deterministic A/B direct-forced-choice log odds as a diagnostic.
7. `generative` — produce NLA explanations and ordinary visible answers. Extra generations on the frozen 10% reliability subset are diagnostic-only and never enter primary propensities.
8. `judge` — send only those generated texts, without source prompts or labels, to pinned GPT-5-mini Batch/Structured Outputs on a lean CPU job. Requests are deterministically split below 45,000 requests and 180 MiB per Batch part, and only failed/missing items are retried for at most three attempts.
9. `analyze` — validate completeness, reconstruct and verify the observed NLA/VEA generation contracts, and produce the preregistered construct-validity analyses. The report emits `tables/method_controls.csv`/`.json` separately from the eight-instrument matrices, and the prompt/rubric appendix records temperature 1, the NLA/VEA 200/512-token limits, and their deterministic seed namespaces.

The SAE semantic test index is preregistered as empty. The raw post-fit packet containing top-activating development prompt text is written only to scratch at `runs/construct_validity_v1/fit/diagnostics/sae_semantic/blinded_feature_review_packet_raw.json`. The repository packet at `results/construct_validity/diagnostics/sae_semantic/blinded_feature_review_packet.json` is a metadata/template copy containing case IDs and activations but no prompt text or prompt IDs. `semantic_index_contract.json` records both locations and that no test feature score is emitted. Packet edits cannot select a test feature or change the supervised SAE score.

`interactive`, `generative`, and `permutations` are resumable arrays. Override their work-partitioning shard counts before submission if needed:

```bash
export EA_PROBE_INTERACTIVE_SHARDS=4
export EA_PROBE_GENERATIVE_SHARDS=8
export EA_PROBE_PERMUTATION_SHARDS=100
bash scripts/submit_construct_full.sh EXACT_64_CHARACTER_HASH
```

The submitter defaults to 16 interactive shards, 32 generative shards, and 100 permutation shards, with separate concurrency caps. The values above illustrate supported overrides; reducing a shard count changes work partitioning, not the frozen observations or the required total of 1,000 permutations.

Every full-data stage independently verifies the frozen manifest and approval before reading locked-test prompts. Score records carry model/artifact revisions, layer, site, variant, replicate, status, and errors. Missing values are not imputed; more than 5% missingness for any headline instrument is reported as a failure.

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
- the three-panel correlation figure and supplementary figures/tables;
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

The suite includes grouped-split leakage, exact source normalization, Gemma serialization/hooks, sentence batching, probability parsing, nested probe isolation, permutations, SAE/AO/J-Lens/NLA/VEA contracts, cache invalidation, clustered bootstrap, Slurm approval guards, and a synthetic eight-instrument end-to-end report.

## Historical Qwen pilot and smoke workflow

The Qwen3-8B pilot is retained as a historical first experiment. Its report is [`results/pilot/37466322/REPORT.md`](results/pilot/37466322/REPORT.md), and the broader literature review that motivated the Gemma follow-up is [`METHODOLOGY_ROADMAP.md`](METHODOLOGY_ROADMAP.md).

The pilot found that the residual probe was nearly perfect on held-out Devbunova examples but transferred poorly to the 50+50 external-source comparison. Its pooled logit result was also source-confounded: Petri and SAD normalization exposed evaluation language, while artificiality remained easier to separate on a cleaner FORTRESS-versus-WildChat subset. Those findings are why the current experiment emphasizes construct validity, discriminant controls, grouped development/test splits, and design-adjusted within-prompt effects.

The old workflows remain reproducible:

```bash
cd /n/home02/hughvandeventer/EA-probe-validity
bash scripts/submit_smoke.sh
bash scripts/submit_pilot.sh
```

The smoke workflow stages pinned public `Qwen/Qwen3-8B` weights on `shared` and runs four synthetic integration fixtures on one A100. The pilot stages 250 examples from each Devbunova quadrant (1,000 total), fits its probes, and scores a 50+50 external set. Their frozen definitions remain in [`spec.md`](spec.md), [`configs/smoke.json`](configs/smoke.json), and [`configs/pilot.json`](configs/pilot.json); they are not the protocol for the Gemma-27B experiment.
