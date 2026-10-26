#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root=artifacts/cfr69_q_four_claim_pilot_20261024
run() {
  tag=$1; shift
  echo "Starting $tag"
  /venv/main/bin/python -u scripts/benchmark_cfr69_p2_four_claim.py \
    --output "$root/$tag" "$@" > "$root/$tag.log" 2>&1
}
run long_8_128 --count 4096 --workers 8 --root-batch 128 --mode cached --reps 16
run long_8_32_r4 --count 4096 --workers 8 --root-batch 32 --mode cached --reps 4
run long_8_32_r8 --count 4096 --workers 8 --root-batch 32 --mode cached --reps 8
run long_8_32_tf32 --count 4096 --workers 8 --root-batch 32 --mode cached --reps 16 --precision tf32
run b_direct --count 256 --workers 4 --root-batch 8 --opponent b --mode compact --reps 16
run b_dedup --count 256 --workers 4 --root-batch 8 --opponent b --mode compact --reps 16 --dedup
run j_dedup --count 256 --workers 4 --root-batch 8 --opponent j --mode compact --reps 16 --dedup
run early_verify --count 8 --workers 1 --root-batch 4 --mode cached --reps 4 --verify --early
