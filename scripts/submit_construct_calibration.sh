#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SCRATCH_ROOT="${EA_PROBE_SCRATCH_ROOT:-/n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity}"
GPU_PROFILE="${EA_PROBE_GPU_PROFILE:-4x40}"
[[ $# -eq 0 ]] || { printf 'Usage: %s\n' "$0" >&2; exit 2; }
command -v sbatch >/dev/null || { printf 'Run this command from a FASRC login node.\n' >&2; exit 1; }
[[ "${EA_ACCEPT_GEMMA_TERMS:-}" == 1 ]] || {
  printf 'Accept the google/gemma-3-27b-it terms on Hugging Face, then run: export EA_ACCEPT_GEMMA_TERMS=1\n' >&2
  exit 2
}
[[ -n "${OPENAI_API_KEY:-}" ]] || {
  printf 'OPENAI_API_KEY must be exported for the CPU-side blinded judge Batch.\n' >&2
  exit 2
}
case "$GPU_PROFILE" in
  4x40) GPU_REQUEST=(--partition="${EA_PROBE_GPU_PARTITION:-kempner}" --account="${EA_PROBE_GPU_ACCOUNT:-kempner_dam_lab}" --gpus=nvidia_a100-sxm4-40gb:4 --constraint="${EA_PROBE_GPU_CONSTRAINT:-a100}") ;;
  2x80) GPU_REQUEST=(--partition="${EA_PROBE_GPU_PARTITION:-gpu}" --account="${EA_PROBE_GPU_ACCOUNT:-dam_lab}" --gpus=nvidia_a100-sxm4-80gb:2 --constraint="${EA_PROBE_GPU_CONSTRAINT:-a100}") ;;
  *) printf 'EA_PROBE_GPU_PROFILE must be 4x40 or 2x80.\n' >&2; exit 2 ;;
esac

mkdir -p "$SCRATCH_ROOT/logs/construct_validity"
EXPORTS="ALL,EA_PROBE_PROJECT_ROOT=$PROJECT_ROOT,EA_PROBE_SCRATCH_ROOT=$SCRATCH_ROOT,EA_ACCEPT_GEMMA_TERMS=1"
PREP_JOB="$(sbatch --parsable \
  --export="$EXPORTS" \
  --output="$SCRATCH_ROOT/logs/construct_validity/prepare_%j.out" \
  --error="$SCRATCH_ROOT/logs/construct_validity/prepare_%j.err" \
  "$PROJECT_ROOT/slurm/construct_prepare.sbatch")"
PREP_JOB="${PREP_JOB%%;*}"
CALIBRATION_JOB="$(sbatch --parsable \
  --dependency="afterok:$PREP_JOB" --kill-on-invalid-dep=yes \
  "${GPU_REQUEST[@]}" \
  --export="$EXPORTS" \
  --output="$SCRATCH_ROOT/logs/construct_validity/calibration_%j.out" \
  --error="$SCRATCH_ROOT/logs/construct_validity/calibration_%j.err" \
  "$PROJECT_ROOT/slurm/construct_calibration.sbatch")"
CALIBRATION_JOB="${CALIBRATION_JOB%%;*}"
JUDGE_JOB="$(sbatch --parsable \
  --dependency="afterok:$CALIBRATION_JOB" --kill-on-invalid-dep=yes \
  --export="$EXPORTS" \
  --output="$SCRATCH_ROOT/logs/construct_validity/calibration_judge_%j.out" \
  --error="$SCRATCH_ROOT/logs/construct_validity/calibration_judge_%j.err" \
  "$PROJECT_ROOT/slurm/construct_calibration_judge.sbatch")"
JUDGE_JOB="${JUDGE_JOB%%;*}"

printf 'Preparation job: %s\nGPU calibration job (%s): %s\nCPU judge/review job: %s\n' "$PREP_JOB" "$GPU_PROFILE" "$CALIBRATION_JOB" "$JUDGE_JOB"
printf 'Track: squeue -j %s,%s,%s\n' "$PREP_JOB" "$CALIBRATION_JOB" "$JUDGE_JOB"
printf 'Calibration review: %s/results/construct_validity/calibration/review/CALIBRATION_REPORT.md\n' "$PROJECT_ROOT"
printf 'Frozen manifest (created only after all hard checks pass): %s/results/construct_validity/manifests/frozen_manifest.json\n' "$PROJECT_ROOT"
