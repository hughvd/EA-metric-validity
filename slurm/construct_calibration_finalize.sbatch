#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --job-name=ea-cv-cal-final
#SBATCH --account=dam_lab
#SBATCH --partition=shared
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
REPORT_ROOT="$PROJECT_ROOT/results/construct_validity/calibration"

module purge
module load python/3.12.11-fasrc02
export PYTHONUNBUFFERED=1
export EA_PROBE_REPO_OUTPUT_ROOT="$PROJECT_ROOT/results/construct_validity"
[[ -x "$PYTHON_BIN" ]] || { printf 'Prepared environment missing: %s\n' "$PYTHON_BIN" >&2; exit 1; }

cd "$PROJECT_ROOT"
"$PYTHON_BIN" -m ea_probe_validity.construct_runner \
  --stage calibration --calibration --calibration-phase finalize \
  --config "$CONFIG" --data-dir "$DATA_DIR" \
  --runtime-root "$RUNTIME_ROOT" --run-root "$RUN_ROOT" \
  --artifact-manifest "$CONTROL_DIR/artifact_manifest.json"
"$PYTHON_BIN" -m ea_probe_validity.calibration_gate evaluate \
  --config "$CONFIG" --observations "$RUN_ROOT/calibration/observations.json" \
  --output "$REPORT_ROOT/report.json" \
  --review-dir "$REPORT_ROOT/review"

STATUS="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$REPORT_ROOT/report.json")"
if [[ "$STATUS" != passed ]]; then
  printf 'Calibration status is %s; no frozen manifest was created. See %s/review/CALIBRATION_REPORT.md\n' "$STATUS" "$REPORT_ROOT" >&2
  exit 3
fi
"$PYTHON_BIN" -m ea_probe_validity.calibration_gate freeze \
  --config "$CONFIG" \
  --artifact-manifest "$CONTROL_DIR/artifact_manifest.json" \
  --data-manifest "$CONTROL_DIR/data_manifest.json" \
  --calibration-report "$REPORT_ROOT/report.json" \
  --project-root "$PROJECT_ROOT" \
  --output "$CONTROL_DIR/frozen_manifest.json"
