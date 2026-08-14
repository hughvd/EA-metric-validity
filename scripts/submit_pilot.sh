#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SCRATCH_ROOT="${EA_PROBE_SCRATCH_ROOT:-/n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity}"
[[ $# -eq 0 ]] || { printf 'Usage: %s\n' "$0" >&2; exit 2; }
command -v sbatch >/dev/null || { printf 'Run from a FASRC login node.\n' >&2; exit 1; }
mkdir -p "$SCRATCH_ROOT/logs"
export EA_PROBE_PROJECT_ROOT="$PROJECT_ROOT" EA_PROBE_SCRATCH_ROOT="$SCRATCH_ROOT"

RUNTIME_JOB="$(sbatch --parsable --partition=test --time=02:00:00 \
  --output="$SCRATCH_ROOT/logs/pilot_runtime_%j.out" --error="$SCRATCH_ROOT/logs/pilot_runtime_%j.err" \
  "$PROJECT_ROOT/slurm/prepare_runtime.sbatch")"; RUNTIME_JOB="${RUNTIME_JOB%%;*}"
DATA_JOB="$(sbatch --parsable --dependency="afterok:$RUNTIME_JOB" --kill-on-invalid-dep=yes \
  --output="$SCRATCH_ROOT/logs/pilot_data_%j.out" --error="$SCRATCH_ROOT/logs/pilot_data_%j.err" \
  "$PROJECT_ROOT/slurm/prepare_pilot_data.sbatch")"; DATA_JOB="${DATA_JOB%%;*}"
PILOT_JOB="$(sbatch --parsable --dependency="afterok:$DATA_JOB" --kill-on-invalid-dep=yes \
  --output="$SCRATCH_ROOT/logs/pilot_%j.out" --error="$SCRATCH_ROOT/logs/pilot_%j.err" \
  "$PROJECT_ROOT/slurm/pilot_qwen3_8b.sbatch")"; PILOT_JOB="${PILOT_JOB%%;*}"

printf 'Runtime job: %s\nDataset job: %s\nA100 pilot job: %s\n' "$RUNTIME_JOB" "$DATA_JOB" "$PILOT_JOB"
printf 'Track: squeue -j %s,%s,%s\n' "$RUNTIME_JOB" "$DATA_JOB" "$PILOT_JOB"
printf 'Dataset review: %s/datasets/pilot_v1/analysis_review.csv\n' "$SCRATCH_ROOT"
printf 'Pilot log: %s/logs/pilot_%s.out\n' "$SCRATCH_ROOT" "$PILOT_JOB"
printf 'Pilot result: %s/results/pilot/%s/manifest.json\n' "$PROJECT_ROOT" "$PILOT_JOB"
