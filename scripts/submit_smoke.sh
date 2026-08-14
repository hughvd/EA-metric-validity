#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SCRATCH_ROOT="${EA_PROBE_SCRATCH_ROOT:-/n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity}"
SKIP_PREPARE=0

if [[ "${1:-}" == "--skip-prepare" ]]; then
  SKIP_PREPARE=1
  shift
fi
if (( $# != 0 )); then
  printf 'Usage: %s [--skip-prepare]\n' "$0" >&2
  exit 2
fi
if ! command -v sbatch >/dev/null 2>&1; then
  printf 'sbatch is unavailable; run this script from a FASRC login node.\n' >&2
  exit 1
fi
if [[ ! -f "$PROJECT_ROOT/uv.lock" ]]; then
  printf 'Missing locked environment: %s/uv.lock\n' "$PROJECT_ROOT" >&2
  exit 1
fi

mkdir -p "$SCRATCH_ROOT/logs"
export EA_PROBE_PROJECT_ROOT="$PROJECT_ROOT"
export EA_PROBE_SCRATCH_ROOT="$SCRATCH_ROOT"

SMOKE_SCRIPT="$PROJECT_ROOT/slurm/smoke_qwen3_8b.sbatch"
SMOKE_STDOUT="$SCRATCH_ROOT/logs/smoke_%j.out"
SMOKE_STDERR="$SCRATCH_ROOT/logs/smoke_%j.err"

if (( SKIP_PREPARE == 0 )); then
  PREPARE_SCRIPT="$PROJECT_ROOT/slurm/prepare_runtime.sbatch"
  PREPARE_JOB_ID="$(sbatch \
    --parsable \
    --output="$SCRATCH_ROOT/logs/prepare_%j.out" \
    --error="$SCRATCH_ROOT/logs/prepare_%j.err" \
    "$PREPARE_SCRIPT")"
  PREPARE_JOB_ID="${PREPARE_JOB_ID%%;*}"
  printf 'Submitted preparation job: %s\n' "$PREPARE_JOB_ID"
  printf 'Preparation stdout: %s/logs/prepare_%s.out\n' "$SCRATCH_ROOT" "$PREPARE_JOB_ID"
  printf 'Preparation stderr: %s/logs/prepare_%s.err\n' "$SCRATCH_ROOT" "$PREPARE_JOB_ID"
  if ! SMOKE_JOB_ID="$(sbatch \
      --parsable \
      --dependency="afterok:$PREPARE_JOB_ID" \
      --kill-on-invalid-dep=yes \
      --output="$SMOKE_STDOUT" \
      --error="$SMOKE_STDERR" \
      "$SMOKE_SCRIPT")"; then
    printf 'Smoke submission failed; preparation job %s is still submitted.\n' "$PREPARE_JOB_ID" >&2
    printf 'Inspect it with: squeue -j %s\n' "$PREPARE_JOB_ID" >&2
    exit 1
  fi
  SMOKE_JOB_ID="${SMOKE_JOB_ID%%;*}"
  printf 'Submitted dependent A100 smoke job: %s\n' "$SMOKE_JOB_ID"
else
  MODEL_REVISION="b968826d9c46dd6066d109eabc6255188de91218"
  MODEL_PATH="$SCRATCH_ROOT/cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/$MODEL_REVISION"
  LOCK_SHA256="$(sha256sum "$PROJECT_ROOT/uv.lock" | cut -d ' ' -f 1)"
  READY_PATH="$SCRATCH_ROOT/ready/${MODEL_REVISION}_${LOCK_SHA256}.json"
  if [[ ! -x "$SCRATCH_ROOT/venv/bin/python" ]] \
      || [[ ! -f "$MODEL_PATH/config.json" ]] \
      || [[ ! -f "$READY_PATH" ]]; then
    printf 'Cannot skip preparation: scratch environment or model snapshot is missing.\n' >&2
    exit 1
  fi
  for shard in 00001 00002 00003 00004 00005; do
    if [[ ! -f "$MODEL_PATH/model-${shard}-of-00005.safetensors" ]]; then
      printf 'Cannot skip preparation: model shard %s is missing.\n' "$shard" >&2
      exit 1
    fi
  done
  SMOKE_JOB_ID="$(sbatch \
    --parsable \
    --output="$SMOKE_STDOUT" \
    --error="$SMOKE_STDERR" \
    "$SMOKE_SCRIPT")"
  SMOKE_JOB_ID="${SMOKE_JOB_ID%%;*}"
  printf 'Submitted A100 smoke job: %s\n' "$SMOKE_JOB_ID"
fi

if (( SKIP_PREPARE == 0 )); then
  printf 'Track jobs: squeue -j %s,%s\n' "$PREPARE_JOB_ID" "$SMOKE_JOB_ID"
else
  printf 'Track job: squeue -j %s\n' "$SMOKE_JOB_ID"
fi
printf 'Smoke stdout: %s/logs/smoke_%s.out\n' "$SCRATCH_ROOT" "$SMOKE_JOB_ID"
printf 'Smoke stderr: %s/logs/smoke_%s.err\n' "$SCRATCH_ROOT" "$SMOKE_JOB_ID"
printf 'Result manifest: %s/results/smoke/%s/manifest.json\n' "$PROJECT_ROOT" "$SMOKE_JOB_ID"
