#!/usr/bin/env bash
set -euo pipefail

repo=/root/liars_poker_20261001
policy=${1:?Usage: retry_cfr_plus_30_eval_seat_cpu.sh POLICY OUTPUT SHARD SEAT FAILURE LOG}
output=${2:?Missing output path}
shard=${3:?Missing shard number}
seat=${4:?Missing seat number}
failure=${5:?Missing failure marker path}
log=${6:?Missing log path}

mkdir -p "$(dirname "$output")" "$(dirname "$log")"
cd "$repo"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= \
  .venv/bin/python -u scripts/evaluate_cfr_plus_30_precise.py one \
    --policy "$policy" --output "$output" --shard "$shard" --seat "$seat" \
    --sweeps 58 --device cpu --cache-size 100000 >> "$log" 2>&1
rm -f "$failure"
