#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
# GPU model/count is supplied by scripts/submit_construct_full.sh.
#SBATCH --mem=256G
#SBATCH --time=36:00:00
#SBATCH --job-name=ea-cv-gpu
#SBATCH --account=kempner_dam_lab
#SBATCH --partition=kempner
#SBATCH --constraint=a100
#SBATCH --open-mode=truncate
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=hughvandeventer@g.harvard.edu

set -euo pipefail
: "${EA_PROBE_STAGE:?EA_PROBE_STAGE is required}"
: "${EA_APPROVED_FROZEN_HASH:?EA_APPROVED_FROZEN_HASH is required}"
case "$EA_PROBE_STAGE" in
  extract|offline|interactive|generative) ;;
  *) printf 'Invalid GPU stage: %s\n' "$EA_PROBE_STAGE" >&2; exit 2 ;;
esac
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
module load cuda/12.4.1-fasrc01
export HF_HOME="$SCRATCH_ROOT/cache/huggingface"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export XDG_CACHE_HOME="$SCRATCH_ROOT/cache/xdg" TORCH_HOME="$SCRATCH_ROOT/cache/torch" TMPDIR="$SCRATCH_ROOT/tmp"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export EA_PROBE_REPO_OUTPUT_ROOT="$PROJECT_ROOT/results/construct_validity"
mkdir -p "$RUN_ROOT/$EA_PROBE_STAGE" "$TORCH_HOME" "$TMPDIR"

cd "$PROJECT_ROOT"
"$PYTHON_BIN" -m ea_probe_validity.workflow_guard \
  --manifest "$CONTROL_DIR/frozen_manifest.json" \
  --approval "$CONTROL_DIR/approval.json" \
  --expected-hash "$EA_APPROVED_FROZEN_HASH"
nvidia-smi
ARGS=(
  --stage "$EA_PROBE_STAGE"
  --config "$CONFIG" --data-dir "$DATA_DIR"
  --runtime-root "$RUNTIME_ROOT" --run-root "$RUN_ROOT"
  --artifact-manifest "$CONTROL_DIR/artifact_manifest.json"
  --frozen-manifest "$CONTROL_DIR/frozen_manifest.json"
  --approval "$CONTROL_DIR/approval.json"
)
if [[ "$EA_PROBE_STAGE" == interactive || "$EA_PROBE_STAGE" == generative ]]; then
  ARGS+=(--shard-index "${SLURM_ARRAY_TASK_ID:-0}" --num-shards "${EA_PROBE_NUM_SHARDS:-1}")
fi
srun "$PYTHON_BIN" -m ea_probe_validity.construct_runner "${ARGS[@]}"
