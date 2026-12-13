#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
set -a
source .env
set +a

export PYTHONPATH="$PWD/src"
export HF_HOME=/n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity/tfidf_restore/hf
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2
export PYTHONUNBUFFERED=1
data_root=/n/netscratch/dam_lab/Lab/hughvandeventer/EA-probe-validity/tfidf_restore

.venv-tfidf/bin/python -m ea_probe_validity.stage_sources \
  --config configs/construct_validity_gemma27.json \
  --output-dir "$data_root/staged" --accept-unverified-source-terms
.venv-tfidf/bin/python -m ea_probe_validity.construct_data \
  --input-dir "$data_root/staged" --output-dir "$data_root/prepared"
.venv-tfidf/bin/python scripts/evaluate_tfidf_test.py \
  --examples "$data_root/prepared/examples.jsonl"
