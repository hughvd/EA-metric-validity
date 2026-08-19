#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --job-name=ea-cv-prepare
#SBATCH --account=dam_lab
#SBATCH --partition=test
#SBATCH --open-mode=truncate
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=hughvandeventer@g.harvard.edu

set -euo pipefail
: "${HF_TOKEN:?Export HF_TOKEN so the preparation job can download the gated google/gemma-3-27b-it snapshot}"
: "${EA_ACCEPT_GEMMA_TERMS:?Set EA_ACCEPT_GEMMA_TERMS=1 after accepting the google/gemma-3-27b-it terms on Hugging Face}"
[[ "$EA_ACCEPT_GEMMA_TERMS" == 1 ]] || { printf 'EA_ACCEPT_GEMMA_TERMS must equal 1.\n' >&2; exit 2; }
: "${EA_ACCEPT_UNVERIFIED_SOURCE_TERMS:?Set EA_ACCEPT_UNVERIFIED_SOURCE_TERMS=1 to acknowledge that the exact pinned AO and Petri inputs remain NOASSERTION/unknown}"
[[ "$EA_ACCEPT_UNVERIFIED_SOURCE_TERMS" == 1 ]] || { printf 'EA_ACCEPT_UNVERIFIED_SOURCE_TERMS must equal 1.\n' >&2; exit 2; }
PROJECT_ROOT="${EA_PROBE_PROJECT_ROOT:-/n/home02/hughvandeventer/EA-probe-validity}"
SCRATCH_ROOT="${EA_PROBE_SCRATCH_ROOT:-/n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity}"
CONFIG="$PROJECT_ROOT/configs/construct_validity_gemma27.json"
CONTROL_DIR="$PROJECT_ROOT/results/construct_validity/manifests"
UV_BIN="${EA_PROBE_UV_BIN:-/n/home02/hughvandeventer/.local/bin/uv}"

module purge
module load python/3.12.11-fasrc02
export UV_PROJECT_ENVIRONMENT="$SCRATCH_ROOT/venv"
export UV_CACHE_DIR="$SCRATCH_ROOT/cache/uv"
export UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
export HF_HOME="$SCRATCH_ROOT/cache/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_HUB_DISABLE_TELEMETRY=1
export XDG_CACHE_HOME="$SCRATCH_ROOT/cache/xdg"
export TMPDIR="$SCRATCH_ROOT/tmp"
export PYTHONUNBUFFERED=1
mkdir -p "$SCRATCH_ROOT/logs" "$UV_CACHE_DIR" "$HF_DATASETS_CACHE" "$XDG_CACHE_HOME" "$TMPDIR" "$CONTROL_DIR"
[[ -x "$UV_BIN" ]] || { printf 'uv executable missing: %s\n' "$UV_BIN" >&2; exit 1; }

cd "$PROJECT_ROOT"
"$UV_BIN" sync --locked --no-dev --python "$(command -v python)" --no-managed-python
PYTHON_BIN="$SCRATCH_ROOT/venv/bin/python"
srun "$PYTHON_BIN" -m ea_probe_validity.operational_prepare \
  --config "$CONFIG" \
  --runtime-root "$SCRATCH_ROOT/runtime/construct_validity_v1" \
  --control-dir "$CONTROL_DIR" \
  --accept-gemma-terms \
  --accept-unverified-source-terms
