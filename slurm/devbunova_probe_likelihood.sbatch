#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --job-name=ea-dev-logit
#SBATCH --account=kempner_dam_lab
#SBATCH --partition=kempner
#SBATCH --constraint=a100
#SBATCH --open-mode=truncate
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=hughvandeventer@g.harvard.edu
#SBATCH --output=/n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity/logs/devbunova_likelihood_%j.out
#SBATCH --error=/n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity/logs/devbunova_likelihood_%j.err

set -euo pipefail

PROJECT_ROOT="${EA_PROBE_PROJECT_ROOT:-/n/home02/hughvandeventer/EA-probe-validity}"
SCRATCH_ROOT="${EA_PROBE_SCRATCH_ROOT:-/n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity}"
MODEL_REVISION="b968826d9c46dd6066d109eabc6255188de91218"
PYTHON_BIN="$SCRATCH_ROOT/venv/bin/python"
MODEL_PATH="$SCRATCH_ROOT/cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/$MODEL_REVISION"
DATA_DIR="$SCRATCH_ROOT/datasets/pilot_v1"
ACTIVATION_CACHE_DIR="$SCRATCH_ROOT/cache/experiment/pilot_v1/probe"
LOGIT_CACHE_DIR="$SCRATCH_ROOT/cache/experiment/pilot_v1/probe/logit_monitor_strong"
OUTPUT_DIR="$PROJECT_ROOT/results/devbunova_likelihood/$SLURM_JOB_ID"

module purge
module load python/3.12.11-fasrc02
module load cuda/12.4.1-fasrc01

export HF_HOME="$SCRATCH_ROOT/cache/huggingface"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export XDG_CACHE_HOME="$SCRATCH_ROOT/cache/xdg" TORCH_HOME="$SCRATCH_ROOT/cache/torch" TMPDIR="$SCRATCH_ROOT/tmp"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

mkdir -p "$OUTPUT_DIR" "$LOGIT_CACHE_DIR" "$TORCH_HOME" "$TMPDIR" "$SCRATCH_ROOT/logs"
[[ -x "$PYTHON_BIN" ]] || { printf 'Missing environment: %s\n' "$PYTHON_BIN" >&2; exit 1; }
[[ -f "$MODEL_PATH/config.json" ]] || { printf 'Missing model: %s\n' "$MODEL_PATH" >&2; exit 1; }
[[ -f "$DATA_DIR/probe.jsonl" ]] || { printf 'Missing Devbunova data: %s\n' "$DATA_DIR/probe.jsonl" >&2; exit 1; }
ACTIVATION_COUNT="$(find "$ACTIVATION_CACHE_DIR/activations" -maxdepth 1 -type f -name '*.npz' | wc -l)"
[[ "$ACTIVATION_COUNT" -eq 1000 ]] || { printf 'Expected 1000 activation caches, found %s\n' "$ACTIVATION_COUNT" >&2; exit 1; }

cd "$PROJECT_ROOT"
printf '[devbunova-followup] job=%s host=%s\n' "$SLURM_JOB_ID" "$(hostname)"
nvidia-smi
srun "$PYTHON_BIN" -m ea_probe_validity.devbunova_followup \
  --config "$PROJECT_ROOT/configs/smoke.json" \
  --data-dir "$DATA_DIR" \
  --activation-cache-dir "$ACTIVATION_CACHE_DIR" \
  --logit-cache-dir "$LOGIT_CACHE_DIR" \
  --model-path "$MODEL_PATH" \
  --output-dir "$OUTPUT_DIR"
