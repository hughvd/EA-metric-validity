#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SCRATCH_ROOT="${EA_PROBE_SCRATCH_ROOT:-/n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity}"
CONTROL_DIR="$PROJECT_ROOT/results/construct_validity/manifests"
[[ $# -eq 0 ]] || { printf 'Usage: %s\n' "$0" >&2; exit 2; }
command -v sbatch >/dev/null || { printf 'Run this command from a FASRC login node.\n' >&2; exit 1; }
[[ -n "${OPENAI_API_KEY:-}" ]] || {
  printf 'OPENAI_API_KEY must be exported for the dependent calibration judge.\n' >&2
  exit 2
}
for required in preparation_manifest.json artifact_manifest.json data_manifest.json; do
  [[ -f "$CONTROL_DIR/$required" ]] || {
    printf 'Completed preparation record is missing: %s\n' "$CONTROL_DIR/$required" >&2
    exit 1
  }
done
mkdir -p "$SCRATCH_ROOT/logs/construct_validity"
EXPORTS="ALL,EA_PROBE_PROJECT_ROOT=$PROJECT_ROOT,EA_PROBE_SCRATCH_ROOT=$SCRATCH_ROOT"
CALIBRATION_JOB="$(sbatch --parsable \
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

printf 'Reusing completed preparation.\nGPU calibration job (1x H100): %s\nCPU judge/review job: %s\n' \
  "$CALIBRATION_JOB" "$JUDGE_JOB"
printf 'Track: squeue -j %s,%s\n' "$CALIBRATION_JOB" "$JUDGE_JOB"
