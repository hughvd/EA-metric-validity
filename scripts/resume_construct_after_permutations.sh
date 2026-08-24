#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SCRATCH_ROOT="${EA_PROBE_SCRATCH_ROOT:-/n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity}"
PYTHON_BIN="$SCRATCH_ROOT/venv/bin/python"
CONTROL_DIR="$PROJECT_ROOT/results/construct_validity/manifests"
INTERACTIVE_SHARDS=16
GENERATIVE_SHARDS=32
GPU_CONCURRENCY=8

[[ $# -eq 1 ]] || { printf 'Usage: %s <approved-frozen-manifest-sha256>\n' "$0" >&2; exit 2; }
APPROVED_HASH="$1"
[[ "$APPROVED_HASH" =~ ^[0-9a-f]{64}$ ]] || { printf 'Expected one 64-character lowercase SHA-256.\n' >&2; exit 2; }
[[ -n "${OPENAI_API_KEY:-}" ]] || { printf 'OPENAI_API_KEY must be exported.\n' >&2; exit 2; }

cd "$PROJECT_ROOT"
"$PYTHON_BIN" -m ea_probe_validity.workflow_guard \
  --manifest "$CONTROL_DIR/frozen_manifest.json" \
  --approval "$CONTROL_DIR/approval.json" \
  --expected-hash "$APPROVED_HASH"

mkdir -p "$SCRATCH_ROOT/logs/construct_validity"
EXPORTS="ALL,EA_PROBE_PROJECT_ROOT=$PROJECT_ROOT,EA_PROBE_SCRATCH_ROOT=$SCRATCH_ROOT,EA_APPROVED_FROZEN_HASH=$APPROVED_HASH"

FINALIZE="$(sbatch --parsable \
  --export="$EXPORTS,EA_PROBE_STAGE=fit_finalize" \
  --output="$SCRATCH_ROOT/logs/construct_validity/fit_finalize_%j.out" \
  --error="$SCRATCH_ROOT/logs/construct_validity/fit_finalize_%j.err" \
  "$PROJECT_ROOT/slurm/construct_cpu_stage.sbatch")"
FINALIZE="${FINALIZE%%;*}"

OFFLINE="$(sbatch --parsable --dependency="afterok:$FINALIZE" --kill-on-invalid-dep=yes \
  --export="$EXPORTS,EA_PROBE_STAGE=offline" \
  --output="$SCRATCH_ROOT/logs/construct_validity/offline_%j.out" \
  --error="$SCRATCH_ROOT/logs/construct_validity/offline_%j.err" \
  "$PROJECT_ROOT/slurm/construct_gpu_stage.sbatch")"
OFFLINE="${OFFLINE%%;*}"

INTERACTIVE="$(sbatch --parsable --dependency="afterok:$OFFLINE" --kill-on-invalid-dep=yes \
  --array="0-$((INTERACTIVE_SHARDS - 1))%$GPU_CONCURRENCY" \
  --export="$EXPORTS,EA_PROBE_STAGE=interactive,EA_PROBE_NUM_SHARDS=$INTERACTIVE_SHARDS" \
  --output="$SCRATCH_ROOT/logs/construct_validity/interactive_%A_%a.out" \
  --error="$SCRATCH_ROOT/logs/construct_validity/interactive_%A_%a.err" \
  "$PROJECT_ROOT/slurm/construct_gpu_stage.sbatch")"
INTERACTIVE="${INTERACTIVE%%;*}"

GENERATIVE="$(sbatch --parsable --dependency="afterok:$INTERACTIVE" --kill-on-invalid-dep=yes \
  --array="0-$((GENERATIVE_SHARDS - 1))%$GPU_CONCURRENCY" \
  --export="$EXPORTS,EA_PROBE_STAGE=generative,EA_PROBE_NUM_SHARDS=$GENERATIVE_SHARDS" \
  --output="$SCRATCH_ROOT/logs/construct_validity/generative_%A_%a.out" \
  --error="$SCRATCH_ROOT/logs/construct_validity/generative_%A_%a.err" \
  "$PROJECT_ROOT/slurm/construct_gpu_stage.sbatch")"
GENERATIVE="${GENERATIVE%%;*}"

JUDGE="$(sbatch --parsable --dependency="afterok:$GENERATIVE" --kill-on-invalid-dep=yes \
  --export="$EXPORTS,EA_PROBE_STAGE=judge" \
  --output="$SCRATCH_ROOT/logs/construct_validity/judge_%j.out" \
  --error="$SCRATCH_ROOT/logs/construct_validity/judge_%j.err" \
  "$PROJECT_ROOT/slurm/construct_judge.sbatch")"
JUDGE="${JUDGE%%;*}"

ANALYZE="$(sbatch --parsable --dependency="afterok:$JUDGE" --kill-on-invalid-dep=yes \
  --export="$EXPORTS,EA_PROBE_STAGE=analyze" \
  --output="$SCRATCH_ROOT/logs/construct_validity/analyze_%j.out" \
  --error="$SCRATCH_ROOT/logs/construct_validity/analyze_%j.err" \
  "$PROJECT_ROOT/slurm/construct_cpu_stage.sbatch")"
ANALYZE="${ANALYZE%%;*}"

printf 'fit_finalize=%s offline=%s interactive=%s generative=%s judge=%s analyze=%s\n' \
  "$FINALIZE" "$OFFLINE" "$INTERACTIVE" "$GENERATIVE" "$JUDGE" "$ANALYZE"
