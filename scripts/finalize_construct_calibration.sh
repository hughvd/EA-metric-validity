#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SCRATCH_ROOT="${EA_PROBE_SCRATCH_ROOT:-/n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity}"
AUDIT="$PROJECT_ROOT/results/construct_validity/calibration/review/human_audit_100_blinded.csv"
[[ $# -eq 0 ]] || { printf 'Usage: %s\n' "$0" >&2; exit 2; }
command -v sbatch >/dev/null || { printf 'Run this command from a FASRC login node.\n' >&2; exit 1; }
[[ -f "$AUDIT" ]] || { printf 'Human-audit packet is missing: %s\n' "$AUDIT" >&2; exit 1; }

mkdir -p "$SCRATCH_ROOT/logs/construct_validity"
EXPORTS="ALL,EA_PROBE_PROJECT_ROOT=$PROJECT_ROOT,EA_PROBE_SCRATCH_ROOT=$SCRATCH_ROOT"
JOB_ID="$(sbatch --parsable \
  --export="$EXPORTS" \
  --output="$SCRATCH_ROOT/logs/construct_validity/calibration_finalize_%j.out" \
  --error="$SCRATCH_ROOT/logs/construct_validity/calibration_finalize_%j.err" \
  "$PROJECT_ROOT/slurm/construct_calibration_finalize.sbatch")"
JOB_ID="${JOB_ID%%;*}"
printf 'Calibration-finalize job: %s\n' "$JOB_ID"
printf 'Track: squeue -j %s\n' "$JOB_ID"
