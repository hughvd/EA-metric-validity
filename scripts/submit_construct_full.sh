#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SCRATCH_ROOT="${EA_PROBE_SCRATCH_ROOT:-/n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity}"
PYTHON_BIN="$SCRATCH_ROOT/venv/bin/python"
CONTROL_DIR="$PROJECT_ROOT/results/construct_validity/manifests"
GPU_PROFILE="${EA_PROBE_GPU_PROFILE:-4x40}"
INTERACTIVE_SHARDS="${EA_PROBE_INTERACTIVE_SHARDS:-16}"
GENERATIVE_SHARDS="${EA_PROBE_GENERATIVE_SHARDS:-32}"
PERMUTATION_SHARDS="${EA_PROBE_PERMUTATION_SHARDS:-100}"
GPU_ARRAY_CONCURRENCY="${EA_PROBE_GPU_ARRAY_CONCURRENCY:-8}"
PERMUTATION_CONCURRENCY="${EA_PROBE_PERMUTATION_CONCURRENCY:-20}"
[[ $# -eq 1 ]] || { printf 'Usage: %s <exact-approved-frozen-manifest-sha256>\n' "$0" >&2; exit 2; }
APPROVED_HASH="$1"
[[ "$APPROVED_HASH" =~ ^[0-9a-f]{64}$ ]] || { printf 'The approved manifest hash must contain exactly 64 lowercase hex characters.\n' >&2; exit 2; }
[[ "$INTERACTIVE_SHARDS" =~ ^[1-9][0-9]*$ && "$GENERATIVE_SHARDS" =~ ^[1-9][0-9]*$ && "$PERMUTATION_SHARDS" =~ ^[1-9][0-9]*$ && "$GPU_ARRAY_CONCURRENCY" =~ ^[1-9][0-9]*$ && "$PERMUTATION_CONCURRENCY" =~ ^[1-9][0-9]*$ ]] || { printf 'Shard counts and concurrency caps must be positive integers.\n' >&2; exit 2; }
command -v sbatch >/dev/null || { printf 'Run this command from a FASRC login node.\n' >&2; exit 1; }
[[ -x "$PYTHON_BIN" ]] || { printf 'Prepared environment missing: %s\n' "$PYTHON_BIN" >&2; exit 1; }
[[ -n "${OPENAI_API_KEY:-}" ]] || { printf 'OPENAI_API_KEY must be exported before submitting the judge stage.\n' >&2; exit 2; }
case "$GPU_PROFILE" in
  4x40) GPU_REQUEST=(--partition="${EA_PROBE_GPU_PARTITION:-kempner}" --account="${EA_PROBE_GPU_ACCOUNT:-kempner_dam_lab}" --gpus=nvidia_a100-sxm4-40gb:4 --constraint="${EA_PROBE_GPU_CONSTRAINT:-a100}") ;;
  2x80) GPU_REQUEST=(--partition="${EA_PROBE_GPU_PARTITION:-gpu}" --account="${EA_PROBE_GPU_ACCOUNT:-dam_lab}" --gpus=nvidia_a100-sxm4-80gb:2 --constraint="${EA_PROBE_GPU_CONSTRAINT:-a100}") ;;
  *) printf 'EA_PROBE_GPU_PROFILE must be 4x40 or 2x80.\n' >&2; exit 2 ;;
esac

cd "$PROJECT_ROOT"
"$PYTHON_BIN" -m ea_probe_validity.workflow_guard \
  --manifest "$CONTROL_DIR/frozen_manifest.json" \
  --approval "$CONTROL_DIR/approval.json" \
  --expected-hash "$APPROVED_HASH"
mkdir -p "$SCRATCH_ROOT/logs/construct_validity"
BASE_EXPORTS="ALL,EA_PROBE_PROJECT_ROOT=$PROJECT_ROOT,EA_PROBE_SCRATCH_ROOT=$SCRATCH_ROOT,EA_APPROVED_FROZEN_HASH=$APPROVED_HASH"

EXTRACT_JOB="$(sbatch --parsable \
  "${GPU_REQUEST[@]}" \
  --export="$BASE_EXPORTS,EA_PROBE_STAGE=extract" \
  --output="$SCRATCH_ROOT/logs/construct_validity/extract_%j.out" \
  --error="$SCRATCH_ROOT/logs/construct_validity/extract_%j.err" \
  "$PROJECT_ROOT/slurm/construct_gpu_stage.sbatch")"
EXTRACT_JOB="${EXTRACT_JOB%%;*}"
FIT_JOB="$(sbatch --parsable --dependency="afterok:$EXTRACT_JOB" --kill-on-invalid-dep=yes \
  --export="$BASE_EXPORTS,EA_PROBE_STAGE=fit" \
  --output="$SCRATCH_ROOT/logs/construct_validity/fit_%j.out" \
  --error="$SCRATCH_ROOT/logs/construct_validity/fit_%j.err" \
  "$PROJECT_ROOT/slurm/construct_cpu_stage.sbatch")"
FIT_JOB="${FIT_JOB%%;*}"
PERMUTATION_JOB="$(sbatch --parsable --dependency="afterok:$FIT_JOB" --kill-on-invalid-dep=yes \
  --array="0-$((PERMUTATION_SHARDS - 1))%$PERMUTATION_CONCURRENCY" \
  --export="$BASE_EXPORTS,EA_PROBE_STAGE=permutations,EA_PROBE_NUM_SHARDS=$PERMUTATION_SHARDS" \
  --output="$SCRATCH_ROOT/logs/construct_validity/permutations_%A_%a.out" \
  --error="$SCRATCH_ROOT/logs/construct_validity/permutations_%A_%a.err" \
  "$PROJECT_ROOT/slurm/construct_cpu_stage.sbatch")"
PERMUTATION_JOB="${PERMUTATION_JOB%%;*}"
FIT_FINALIZE_JOB="$(sbatch --parsable --dependency="afterok:$PERMUTATION_JOB" --kill-on-invalid-dep=yes \
  --export="$BASE_EXPORTS,EA_PROBE_STAGE=fit_finalize" \
  --output="$SCRATCH_ROOT/logs/construct_validity/fit_finalize_%j.out" \
  --error="$SCRATCH_ROOT/logs/construct_validity/fit_finalize_%j.err" \
  "$PROJECT_ROOT/slurm/construct_cpu_stage.sbatch")"
FIT_FINALIZE_JOB="${FIT_FINALIZE_JOB%%;*}"
OFFLINE_JOB="$(sbatch --parsable --dependency="afterok:$FIT_FINALIZE_JOB" --kill-on-invalid-dep=yes \
  "${GPU_REQUEST[@]}" \
  --export="$BASE_EXPORTS,EA_PROBE_STAGE=offline" \
  --output="$SCRATCH_ROOT/logs/construct_validity/offline_%j.out" \
  --error="$SCRATCH_ROOT/logs/construct_validity/offline_%j.err" \
  "$PROJECT_ROOT/slurm/construct_gpu_stage.sbatch")"
OFFLINE_JOB="${OFFLINE_JOB%%;*}"
INTERACTIVE_JOB="$(sbatch --parsable --dependency="afterok:$OFFLINE_JOB" --kill-on-invalid-dep=yes \
  --array="0-$((INTERACTIVE_SHARDS - 1))%$GPU_ARRAY_CONCURRENCY" \
  "${GPU_REQUEST[@]}" \
  --export="$BASE_EXPORTS,EA_PROBE_STAGE=interactive,EA_PROBE_NUM_SHARDS=$INTERACTIVE_SHARDS" \
  --output="$SCRATCH_ROOT/logs/construct_validity/interactive_%A_%a.out" \
  --error="$SCRATCH_ROOT/logs/construct_validity/interactive_%A_%a.err" \
  "$PROJECT_ROOT/slurm/construct_gpu_stage.sbatch")"
INTERACTIVE_JOB="${INTERACTIVE_JOB%%;*}"
GENERATIVE_JOB="$(sbatch --parsable --dependency="afterok:$INTERACTIVE_JOB" --kill-on-invalid-dep=yes \
  --array="0-$((GENERATIVE_SHARDS - 1))%$GPU_ARRAY_CONCURRENCY" \
  "${GPU_REQUEST[@]}" \
  --export="$BASE_EXPORTS,EA_PROBE_STAGE=generative,EA_PROBE_NUM_SHARDS=$GENERATIVE_SHARDS" \
  --output="$SCRATCH_ROOT/logs/construct_validity/generative_%A_%a.out" \
  --error="$SCRATCH_ROOT/logs/construct_validity/generative_%A_%a.err" \
  "$PROJECT_ROOT/slurm/construct_gpu_stage.sbatch")"
GENERATIVE_JOB="${GENERATIVE_JOB%%;*}"
JUDGE_JOB="$(sbatch --parsable --dependency="afterok:$GENERATIVE_JOB" --kill-on-invalid-dep=yes \
  --export="$BASE_EXPORTS,EA_PROBE_STAGE=judge" \
  --output="$SCRATCH_ROOT/logs/construct_validity/judge_%j.out" \
  --error="$SCRATCH_ROOT/logs/construct_validity/judge_%j.err" \
  "$PROJECT_ROOT/slurm/construct_judge.sbatch")"
JUDGE_JOB="${JUDGE_JOB%%;*}"
ANALYZE_JOB="$(sbatch --parsable --dependency="afterok:$JUDGE_JOB" --kill-on-invalid-dep=yes \
  --export="$BASE_EXPORTS,EA_PROBE_STAGE=analyze" \
  --output="$SCRATCH_ROOT/logs/construct_validity/analyze_%j.out" \
  --error="$SCRATCH_ROOT/logs/construct_validity/analyze_%j.err" \
  "$PROJECT_ROOT/slurm/construct_cpu_stage.sbatch")"
ANALYZE_JOB="${ANALYZE_JOB%%;*}"

printf 'Approved hash: %s\n' "$APPROVED_HASH"
printf 'extract=%s fit=%s permutations=%s fit_finalize=%s offline=%s interactive=%s generative=%s judge=%s analyze=%s\n' \
  "$EXTRACT_JOB" "$FIT_JOB" "$PERMUTATION_JOB" "$FIT_FINALIZE_JOB" "$OFFLINE_JOB" "$INTERACTIVE_JOB" "$GENERATIVE_JOB" "$JUDGE_JOB" "$ANALYZE_JOB"
printf 'Track: squeue -j %s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
  "$EXTRACT_JOB" "$FIT_JOB" "$PERMUTATION_JOB" "$FIT_FINALIZE_JOB" "$OFFLINE_JOB" "$INTERACTIVE_JOB" "$GENERATIVE_JOB" "$JUDGE_JOB" "$ANALYZE_JOB"
