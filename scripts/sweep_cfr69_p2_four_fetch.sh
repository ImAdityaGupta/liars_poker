#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root=artifacts/cfr69_q_four_claim_pilot_20261024
for batch in 1024 2048; do
  /venv/main/bin/python -u scripts/benchmark_cfr69_p2_four_claim.py \
    --output "$root/fetch_$batch" --count 4096 --workers 8 --root-batch 32 \
    --fetch-batch "$batch" --mode cached --reps 16 > "$root/fetch_$batch.log" 2>&1
done
/venv/main/bin/python -u scripts/benchmark_cfr69_p2_four_claim.py \
  --output "$root/j_gpu_2048" --count 2048 --workers 8 --root-batch 8 \
  --opponent j --dedup --draw gpu --mode compact --reps 16 > "$root/j_gpu_2048.log" 2>&1
