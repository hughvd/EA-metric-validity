#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SCRATCH_ROOT="${EA_PROBE_SCRATCH_ROOT:-/n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity}"
PYTHON_BIN="$SCRATCH_ROOT/venv/bin/python"
CONTROL_DIR="$PROJECT_ROOT/results/construct_validity/manifests"
[[ $# -eq 1 ]] || { printf 'Usage: %s <exact-frozen-manifest-sha256>\n' "$0" >&2; exit 2; }
[[ "$1" =~ ^[0-9a-f]{64}$ ]] || { printf 'Approval requires the exact 64-character hash printed by calibration.\n' >&2; exit 2; }
[[ -x "$PYTHON_BIN" ]] || { printf 'Prepared environment missing: %s\n' "$PYTHON_BIN" >&2; exit 1; }
cd "$PROJECT_ROOT"
"$PYTHON_BIN" -m ea_probe_validity.calibration_gate approve \
  --manifest "$CONTROL_DIR/frozen_manifest.json" \
  --hash "$1" \
  --output "$CONTROL_DIR/approval.json" \
  --reviewer "${USER:-unspecified}"
