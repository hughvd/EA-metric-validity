#!/bin/bash
set -euo pipefail

[[ $# -eq 1 ]] || {
  printf 'Usage: %s <frozen-manifest-sha256>\n' "$0" >&2
  exit 2
}

APPROVED_HASH="$1"
PROJECT_ROOT="/n/home02/hughvandeventer/EA-probe-validity"
SCRATCH_ROOT="/n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity"
LOG_DIR="$SCRATCH_ROOT/logs/construct_validity"

mkdir -p "$LOG_DIR"

JOB_ID="$(sbatch --parsable \
  --export="ALL,EA_PROBE_PROJECT_ROOT=$PROJECT_ROOT,EA_PROBE_SCRATCH_ROOT=$SCRATCH_ROOT,EA_PROBE_STAGE=analyze,EA_APPROVED_FROZEN_HASH=$APPROVED_HASH" \
  --output="$LOG_DIR/analyze_%j.out" \
  --error="$LOG_DIR/analyze_%j.err" \
  "$PROJECT_ROOT/slurm/construct_cpu_stage.sbatch")"

printf 'submitted analyze=%s\n' "${JOB_ID%%;*}"
