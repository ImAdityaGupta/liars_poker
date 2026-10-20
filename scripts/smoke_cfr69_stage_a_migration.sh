#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
source_run=artifacts/cfr69_regret_weight_stage_a_20261015/W1-8
scratch=$(mktemp -d /root/liars_poker/artifacts/cfr69_stage_a_migration_smoke.XXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
cp "$source_run/latest_checkpoint.pt.gz" "$source_run/manifest.json" "$source_run/controller_state.json" "$scratch/"
/venv/main/bin/python -u scripts/run_cfr_plus_69_sparse_adaptive.py \
  --run-dir "$scratch" --k-start 65 --k-end 65 \
  --edge-target 200000 --edge-max-k 131070 --edge-record-fraction 0.8 \
  --snapshot-iterations 500 --compressed-checkpoint --checkpoint-format zstd \
  --regret-lr-mode fixed --regret-fixed-lr 0.0003 --traversal-batch-size 128 \
  --max-iterations 500 --action-schedule 69 8 8 --regret-record-weighting unit \
  --traversal-batch-override 512 --adaptive-traversal-batch
test -s "$scratch/latest_checkpoint.pt.zst"
/venv/main/bin/python -m json.tool "$scratch/manifest.json" >/dev/null
echo 'Gzip-to-zstd migration smoke passed at iteration 500.'
