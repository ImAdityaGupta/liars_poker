#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root=artifacts/cfr69_q_four_claim_pilot_20261024
for config in reference_8_1_cpu compact_8_1_cpu cached_8_1_cpu cached_8_8_cpu cached_8_32_cpu cached_8_32_gpu cached_4_32_gpu cached_16_32_gpu; do
  IFS=_ read -r mode workers batch draw <<< "$config"
  echo "Starting $config"
  /venv/main/bin/python -u scripts/benchmark_cfr69_p2_four_claim.py \
    --output "$root/$config" --count 512 --workers "$workers" \
    --root-batch "$batch" --mode "$mode" --draw "$draw" --reps 16 \
    > "$root/$config.log" 2>&1
  cat "$root/$config/metrics.json"
done
