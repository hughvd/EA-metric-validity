#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --job-name=ea-smoke
#SBATCH --account=kempner_dam_lab
#SBATCH --partition=kempner
#SBATCH --constraint=a100
#SBATCH --open-mode=truncate
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=hughvandeventer@g.harvard.edu
#SBATCH --output=/n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity/logs/smoke_%j.out
#SBATCH --error=/n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity/logs/smoke_%j.err

set -euo pipefail

PROJECT_ROOT="${EA_PROBE_PROJECT_ROOT:-/n/home02/hughvandeventer/EA-probe-validity}"
SCRATCH_ROOT="${EA_PROBE_SCRATCH_ROOT:-/n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity}"
MODEL_REVISION="b968826d9c46dd6066d109eabc6255188de91218"

module purge
module load python/3.12.11-fasrc02
module load cuda/12.4.1-fasrc01

export UV_PROJECT_ENVIRONMENT="$SCRATCH_ROOT/venv"
export HF_HOME="$SCRATCH_ROOT/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export TORCH_HOME="$SCRATCH_ROOT/cache/torch"
export XDG_CACHE_HOME="$SCRATCH_ROOT/cache/xdg"
export TMPDIR="$SCRATCH_ROOT/tmp"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

MODEL_PATH="$HF_HUB_CACHE/models--Qwen--Qwen3-8B/snapshots/$MODEL_REVISION"
OUTPUT_DIR="$PROJECT_ROOT/results/smoke/$SLURM_JOB_ID"
CACHE_DIR="$SCRATCH_ROOT/cache/experiment/smoke"
PYTHON_BIN="$UV_PROJECT_ENVIRONMENT/bin/python"
LOCK_SHA256="$(sha256sum "$PROJECT_ROOT/uv.lock" | cut -d ' ' -f 1)"
READY_PATH="$SCRATCH_ROOT/ready/${MODEL_REVISION}_${LOCK_SHA256}.json"

mkdir -p "$OUTPUT_DIR" "$CACHE_DIR" "$TORCH_HOME" "$TMPDIR"
if [[ ! -x "$PYTHON_BIN" ]]; then
  printf 'Prepared environment is missing: %s\n' "$PYTHON_BIN" >&2
  exit 1
fi
if [[ ! -f "$MODEL_PATH/config.json" ]]; then
  printf 'Prepared model snapshot is missing: %s\n' "$MODEL_PATH" >&2
  exit 1
fi
if [[ ! -f "$READY_PATH" ]]; then
  printf 'Matching preparation sentinel is missing: %s\n' "$READY_PATH" >&2
  exit 1
fi
for shard in 00001 00002 00003 00004 00005; do
  if [[ ! -f "$MODEL_PATH/model-${shard}-of-00005.safetensors" ]]; then
    printf 'Prepared model shard is missing: model-%s-of-00005.safetensors\n' "$shard" >&2
    exit 1
  fi
done

cd "$PROJECT_ROOT"
printf '[smoke] job=%s host=%s model=%s\n' "$SLURM_JOB_ID" "$(hostname)" "$MODEL_PATH"
nvidia-smi
srun "$PYTHON_BIN" -m ea_probe_validity.smoke \
  --config "$PROJECT_ROOT/configs/smoke.json" \
  --output-dir "$OUTPUT_DIR" \
  --cache-dir "$CACHE_DIR" \
  --model-path "$MODEL_PATH" \
  --local-files-only
