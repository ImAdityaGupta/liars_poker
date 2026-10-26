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
run shared_verify --count 8 --workers 1 --root-batch 4 --mode cached --reps 4 --verify --shared-replicas
run shared_early_verify --count 4 --workers 1 --root-batch 2 --mode cached --reps 4 --verify --shared-replicas --early
run shared_d1_4096 --count 4096 --workers 8 --root-batch 32 --mode cached --reps 16 --draw gpu --shared-replicas
run b_gpu_2048 --count 2048 --workers 8 --root-batch 8 --opponent b --mode compact --reps 16 --dedup --draw gpu
run b_shared_2048 --count 2048 --workers 8 --root-batch 8 --opponent b --mode compact --reps 16 --draw gpu --shared-replicas
run j_shared_2048 --count 2048 --workers 8 --root-batch 8 --opponent j --mode compact --reps 16 --draw gpu --shared-replicas
