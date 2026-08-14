#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
# Three 23-hour resumable Batch attempts fit within the shared partition's
# three-day limit; this job holds only two CPU cores and no GPU.
#SBATCH --time=71:30:00
#SBATCH --job-name=ea-cv-judge
#SBATCH --account=dam_lab
#SBATCH --partition=shared
#SBATCH --open-mode=truncate
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=hughvandeventer@g.harvard.edu

set -euo pipefail
: "${EA_APPROVED_FROZEN_HASH:?EA_APPROVED_FROZEN_HASH is required}"
: "${OPENAI_API_KEY:?OPENAI_API_KEY is required}"
PROJECT_ROOT="${EA_PROBE_PROJECT_ROOT:-/n/home02/hughvandeventer/EA-probe-validity}"
SCRATCH_ROOT="${EA_PROBE_SCRATCH_ROOT:-/n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity}"
CONFIG="$PROJECT_ROOT/configs/construct_validity_gemma27.json"
CONTROL_DIR="$PROJECT_ROOT/results/construct_validity/manifests"
DATA_DIR="$SCRATCH_ROOT/runtime/construct_validity_v1/datasets/construct_validity_v1/prepared"
RUNTIME_ROOT="$SCRATCH_ROOT/runtime/construct_validity_v1"
RUN_ROOT="$SCRATCH_ROOT/runs/construct_validity_v1"
PYTHON_BIN="$SCRATCH_ROOT/venv/bin/python"

module purge
module load python/3.12.11-fasrc02
export HF_HOME="$SCRATCH_ROOT/cache/huggingface"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export XDG_CACHE_HOME="$SCRATCH_ROOT/cache/xdg" TMPDIR="$SCRATCH_ROOT/tmp"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export EA_PROBE_REPO_OUTPUT_ROOT="$PROJECT_ROOT/results/construct_validity"
mkdir -p "$RUN_ROOT/judge" "$TMPDIR"

cd "$PROJECT_ROOT"
"$PYTHON_BIN" -m ea_probe_validity.workflow_guard \
  --manifest "$CONTROL_DIR/frozen_manifest.json" \
  --approval "$CONTROL_DIR/approval.json" \
  --expected-hash "$EA_APPROVED_FROZEN_HASH"
srun "$PYTHON_BIN" -m ea_probe_validity.construct_runner \
  --stage judge \
  --config "$CONFIG" --data-dir "$DATA_DIR" \
  --runtime-root "$RUNTIME_ROOT" --run-root "$RUN_ROOT" \
  --artifact-manifest "$CONTROL_DIR/artifact_manifest.json" \
  --frozen-manifest "$CONTROL_DIR/frozen_manifest.json" \
  --approval "$CONTROL_DIR/approval.json"
