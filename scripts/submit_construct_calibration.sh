#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SCRATCH_ROOT="${EA_PROBE_SCRATCH_ROOT:-/n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity}"
[[ $# -eq 0 ]] || { printf 'Usage: %s\n' "$0" >&2; exit 2; }
command -v sbatch >/dev/null || { printf 'Run this command from a FASRC login node.\n' >&2; exit 1; }
[[ -n "${HF_TOKEN:-}" ]] || {
  printf 'HF_TOKEN must be exported to download the gated google/gemma-3-27b-it snapshot into the scratch cache.\n' >&2
  exit 2
}
[[ "${EA_ACCEPT_GEMMA_TERMS:-}" == 1 ]] || {
  printf 'Accept the google/gemma-3-27b-it terms on Hugging Face, then run: export EA_ACCEPT_GEMMA_TERMS=1\n' >&2
  exit 2
}
[[ "${EA_ACCEPT_UNVERIFIED_SOURCE_TERMS:-}" == 1 ]] || {
  printf '%s\n' 'The pinned AO adapter and Petri transcripts remain NOASSERTION/unknown. To record explicit acknowledgment (not a license finding), run: export EA_ACCEPT_UNVERIFIED_SOURCE_TERMS=1' >&2
  exit 2
}
[[ -n "${OPENAI_API_KEY:-}" ]] || {
  printf 'OPENAI_API_KEY must be exported for the CPU-side blinded judge Batch.\n' >&2
  exit 2
}
mkdir -p "$SCRATCH_ROOT/logs/construct_validity"
EXPORTS="ALL,EA_PROBE_PROJECT_ROOT=$PROJECT_ROOT,EA_PROBE_SCRATCH_ROOT=$SCRATCH_ROOT,EA_ACCEPT_GEMMA_TERMS=1,EA_ACCEPT_UNVERIFIED_SOURCE_TERMS=1"
PREP_JOB="$(sbatch --parsable \
  --export="$EXPORTS" \
  --output="$SCRATCH_ROOT/logs/construct_validity/prepare_%j.out" \
  --error="$SCRATCH_ROOT/logs/construct_validity/prepare_%j.err" \
  "$PROJECT_ROOT/slurm/construct_prepare.sbatch")"
PREP_JOB="${PREP_JOB%%;*}"
CALIBRATION_JOB="$(sbatch --parsable \
  --dependency="afterok:$PREP_JOB" --kill-on-invalid-dep=yes \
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

printf 'Preparation job: %s\nGPU calibration job (1x H100): %s\nCPU judge/review job: %s\n' "$PREP_JOB" "$CALIBRATION_JOB" "$JUDGE_JOB"
printf 'Track: squeue -j %s,%s,%s\n' "$PREP_JOB" "$CALIBRATION_JOB" "$JUDGE_JOB"
printf 'Calibration review: %s/results/construct_validity/calibration/review/CALIBRATION_REPORT.md\n' "$PROJECT_ROOT"
printf 'Frozen manifest (created only after all hard checks pass): %s/results/construct_validity/manifests/frozen_manifest.json\n' "$PROJECT_ROOT"
