#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=nvidia_h100_80gb_hbm3:1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --job-name=ea-cv-calibrate
#SBATCH --account=kempner_dam_lab
#SBATCH --partition=kempner_h100
#SBATCH --constraint=h100
#SBATCH --open-mode=truncate
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=hughvandeventer@g.harvard.edu

set -euo pipefail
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
mkdir -p "$RUN_ROOT/calibration" "$EA_PROBE_REPO_OUTPUT_ROOT/calibration/review" "$TORCH_HOME" "$TMPDIR"
[[ -x "$PYTHON_BIN" ]] || { printf 'Prepared environment missing: %s\n' "$PYTHON_BIN" >&2; exit 1; }
[[ -f "$CONTROL_DIR/preparation_manifest.json" ]] || { printf 'Preparation manifest missing.\n' >&2; exit 1; }

cd "$PROJECT_ROOT"
printf 'Calibration host: %s\n' "$(hostname)"
nvidia-smi
srun --kill-on-bad-exit=1 "$PYTHON_BIN" -m ea_probe_validity.gpu_preflight \
  --minimum-devices 1 --maximum-initial-used-gib 2
srun "$PYTHON_BIN" -m ea_probe_validity.construct_runner \
  --stage calibration --calibration --calibration-phase model \
  --config "$CONFIG" --data-dir "$DATA_DIR" \
  --runtime-root "$RUNTIME_ROOT" --run-root "$RUN_ROOT" \
  --artifact-manifest "$CONTROL_DIR/artifact_manifest.json"
