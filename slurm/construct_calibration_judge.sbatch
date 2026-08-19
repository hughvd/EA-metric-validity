#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=25:00:00
#SBATCH --job-name=ea-cv-cal-judge
#SBATCH --account=dam_lab
#SBATCH --partition=sapphire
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
export PYTHONUNBUFFERED=1
export EA_PROBE_REPO_OUTPUT_ROOT="$PROJECT_ROOT/results/construct_validity"
[[ -x "$PYTHON_BIN" ]] || { printf 'Prepared environment missing: %s\n' "$PYTHON_BIN" >&2; exit 1; }
[[ -n "${OPENAI_API_KEY:-}" ]] || { printf 'OPENAI_API_KEY is required for blinded calibration judging.\n' >&2; exit 2; }

cd "$PROJECT_ROOT"
"$PYTHON_BIN" -m ea_probe_validity.construct_runner \
  --stage calibration --calibration --calibration-phase judge \
  --config "$CONFIG" --data-dir "$DATA_DIR" \
  --runtime-root "$RUNTIME_ROOT" --run-root "$RUN_ROOT" \
  --artifact-manifest "$CONTROL_DIR/artifact_manifest.json"

OBSERVATIONS="$RUN_ROOT/calibration/observations.json"
"$PYTHON_BIN" -m ea_probe_validity.calibration_gate evaluate \
  --config "$CONFIG" --observations "$OBSERVATIONS" \
  --output "$EA_PROBE_REPO_OUTPUT_ROOT/calibration/report.json" \
  --review-dir "$EA_PROBE_REPO_OUTPUT_ROOT/calibration/review"
printf 'GPU work is released. Complete the blinded human audit, then run scripts/finalize_construct_calibration.sh.\n'
