#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --job-name=ea-prepare
#SBATCH --account=dam_lab
#SBATCH --partition=sapphire
#SBATCH --open-mode=truncate
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=hughvandeventer@g.harvard.edu
#SBATCH --output=/n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity/logs/prepare_%j.out
#SBATCH --error=/n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity/logs/prepare_%j.err

set -euo pipefail

PROJECT_ROOT="${EA_PROBE_PROJECT_ROOT:-/n/home02/hughvandeventer/EA-probe-validity}"
SCRATCH_ROOT="${EA_PROBE_SCRATCH_ROOT:-/n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity}"
MODEL_ID="Qwen/Qwen3-8B"
MODEL_REVISION="b968826d9c46dd6066d109eabc6255188de91218"
UV_BIN="/n/home02/hughvandeventer/.local/bin/uv"
HF_CLI="/n/holylfs06/LABS/kempner_shared/Everyone/common_envs/hf_hub/bin/huggingface-cli"

module purge
module load python/3.12.11-fasrc02

export UV_PROJECT_ENVIRONMENT="$SCRATCH_ROOT/venv"
export UV_CACHE_DIR="$SCRATCH_ROOT/cache/uv"
export UV_LINK_MODE=copy
export UV_PYTHON_DOWNLOADS=never
export HF_HOME="$SCRATCH_ROOT/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_DISABLE_TELEMETRY=1
export XDG_CACHE_HOME="$SCRATCH_ROOT/cache/xdg"
export TMPDIR="$SCRATCH_ROOT/tmp"

mkdir -p \
  "$SCRATCH_ROOT/logs" \
  "$SCRATCH_ROOT/ready" \
  "$UV_CACHE_DIR" \
  "$HF_HUB_CACHE" \
  "$XDG_CACHE_HOME" \
  "$TMPDIR"

if [[ ! -x "$UV_BIN" ]]; then
  printf 'uv executable not found: %s\n' "$UV_BIN" >&2
  exit 1
fi
if [[ ! -x "$HF_CLI" ]]; then
  printf 'Kempner Hugging Face CLI not found: %s\n' "$HF_CLI" >&2
  exit 1
fi

cd "$PROJECT_ROOT"
printf '[prepare] syncing locked environment to %s\n' "$UV_PROJECT_ENVIRONMENT"
"$UV_BIN" sync \
  --locked \
  --no-dev \
  --python "$(command -v python)" \
  --no-managed-python

printf '[prepare] staging %s at revision %s\n' "$MODEL_ID" "$MODEL_REVISION"
"$HF_CLI" download "$MODEL_ID" \
  --revision "$MODEL_REVISION" \
  --cache-dir "$HF_HUB_CACHE" \
  --max-workers "$SLURM_CPUS_PER_TASK"

SNAPSHOT_DIR="$HF_HUB_CACHE/models--Qwen--Qwen3-8B/snapshots/$MODEL_REVISION"
if [[ ! -f "$SNAPSHOT_DIR/config.json" ]] || [[ ! -f "$SNAPSHOT_DIR/model.safetensors.index.json" ]]; then
  printf 'Staged snapshot is incomplete: %s\n' "$SNAPSHOT_DIR" >&2
  exit 1
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
LOCK_SHA256="$(sha256sum "$PROJECT_ROOT/uv.lock" | cut -d ' ' -f 1)"
READY_PATH="$SCRATCH_ROOT/ready/${MODEL_REVISION}_${LOCK_SHA256}.json"
READY_TEMP="$READY_PATH.$SLURM_JOB_ID.tmp"
"$UV_PROJECT_ENVIRONMENT/bin/python" -m ea_probe_validity.preflight \
  --config "$PROJECT_ROOT/configs/smoke.json" \
  --model-path "$SNAPSHOT_DIR" \
  --output "$READY_TEMP"

"$UV_PROJECT_ENVIRONMENT/bin/python" - <<'PY'
from importlib.metadata import version

for package in ("torch", "transformers", "accelerate", "numpy", "safetensors"):
    print(f"[prepare] {package}={version(package)}")
PY
mv "$READY_TEMP" "$READY_PATH"
printf '[prepare] runtime and model snapshot are ready: %s\n' "$READY_PATH"
