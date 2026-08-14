#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --job-name=ea-data
#SBATCH --account=dam_lab
#SBATCH --partition=test
#SBATCH --open-mode=truncate
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=hughvandeventer@g.harvard.edu

set -euo pipefail
PROJECT_ROOT="${EA_PROBE_PROJECT_ROOT:-/n/home02/hughvandeventer/EA-probe-validity}"
SCRATCH_ROOT="${EA_PROBE_SCRATCH_ROOT:-/n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity}"
PYTHON_BIN="$SCRATCH_ROOT/venv/bin/python"
DATA_DIR="$SCRATCH_ROOT/datasets/pilot_v1"

module purge
module load python/3.12.11-fasrc02
export HF_HOME="$SCRATCH_ROOT/cache/huggingface"
export HF_DATASETS_CACHE="$SCRATCH_ROOT/cache/huggingface/datasets"
export HF_HUB_DISABLE_TELEMETRY=1
export XDG_CACHE_HOME="$SCRATCH_ROOT/cache/xdg"
export TMPDIR="$SCRATCH_ROOT/tmp"
export PYTHONUNBUFFERED=1
mkdir -p "$DATA_DIR" "$HF_DATASETS_CACHE" "$TMPDIR"
if [[ ! -x "$PYTHON_BIN" ]]; then
  printf 'Prepared environment is missing: %s\n' "$PYTHON_BIN" >&2
  exit 1
fi
cd "$PROJECT_ROOT"
srun "$PYTHON_BIN" -m ea_probe_validity.prepare_data \
  --config "$PROJECT_ROOT/configs/pilot.json" \
  --output-dir "$DATA_DIR"

