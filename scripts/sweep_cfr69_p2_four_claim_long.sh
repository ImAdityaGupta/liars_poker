#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root=artifacts/cfr69_q_four_claim_pilot_20261024
for config in 4_32 8_32 16_32 24_32 8_128; do
  IFS=_ read -r workers batch <<< "$config"
  echo "Starting long_$config"
  /venv/main/bin/python -u scripts/benchmark_cfr69_p2_four_claim.py \
    --output "$root/long_$config" --count 4096 --workers "$workers" \
    --root-batch "$batch" --mode cached --draw cpu --reps 16 \
    > "$root/long_$config.log" 2>&1
done
for config in b_direct b_dedup j_dedup; do
  IFS=_ read -r opponent inference <<< "$config"
  extra=()
  if [[ "$inference" = dedup ]]; then extra+=(--dedup); fi
  echo "Starting $config"
  /venv/main/bin/python -u scripts/benchmark_cfr69_p2_four_claim.py \
    --output "$root/$config" --count 256 --workers 4 --root-batch 8 \
    --opponent "$opponent" --mode compact --draw cpu --reps 16 "${extra[@]}" \
    > "$root/$config.log" 2>&1
done
echo 'Starting early_verify'
/venv/main/bin/python -u scripts/benchmark_cfr69_p2_four_claim.py \
  --output "$root/early_verify" --count 8 --workers 1 --root-batch 4 \
  --mode cached --draw cpu --reps 4 --verify --early > "$root/early_verify.log" 2>&1
