#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker
python_bin=/venv/main/bin/python
source_run=artifacts/cfr69_regret_weight_stage_a_20261015/W1-8
output_root=artifacts/cfr69_precision_comparison_20261015
mkdir -p "$output_root"

if tmux has-session -t cfr69_stage_a_train 2>/dev/null; then
  echo 'Stage A must be paused before running the comparison' >&2
  exit 1
fi

for mode in fp32 bf16 tf32 combined; do
  run="$output_root/prec_$mode"
  mkdir -p "$run"
  if [[ ! -f "$run/manifest.json" ]]; then
    cp "$source_run/manifest.json" "$run/manifest.json"
    cp --reflink=auto "$source_run/latest_checkpoint.pt.zst" "$run/latest_checkpoint.pt.zst"
  fi
  precision=highest
  amp=()
  if [[ "$mode" == tf32 || "$mode" == combined ]]; then
    precision=high
  fi
  if [[ "$mode" == bf16 || "$mode" == combined ]]; then
    amp=(--inference-amp-dtype bfloat16)
  fi
  "$python_bin" -u scripts/run_cfr_plus_69_sparse_adaptive.py \
    --run-dir "$run" --k-start 65 --k-end 65 \
    --edge-target 200000 --edge-max-k 131070 --edge-record-fraction 0.8 \
    --snapshot-iterations 500 --compressed-checkpoint --checkpoint-format zstd \
    --regret-lr-mode fixed --regret-fixed-lr 0.0003 \
    --regret-record-weighting unit --action-schedule 69 8 8 \
    --traversal-batch-size 128 --adaptive-traversal-batch \
    --matmul-precision "$precision" "${amp[@]}" \
    --max-iterations 10500 >> "$run/train.log" 2>&1
  test -f "$run/snapshots/00010500i/READY.json"
  printf '%s complete\n' "$mode"
done
