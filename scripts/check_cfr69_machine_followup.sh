#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMPY_MADVISE_HUGEPAGE=0
py=/venv/main/bin/python
out=artifacts/cfr69_machine_benchmark
"$py" scripts/check_cfr69_mu_port.py > "$out/mu_checks_extended.log" 2>&1
if [ "$1" = 6000d ]; then
  # A larger panel avoids favoring eight workers merely because the short
  # tuning panel supplied too few tasks to the 24-worker configuration.
  timeout 180 "$py" scripts/benchmark_cfr69_p2_four_claim.py \
    --output "$out/d1_high_concurrency_confirmation" \
    --blueprint artifacts/cfr69_hybrid_both_20261026/snapshots/00013500i/average_policy \
    --snapshot artifacts/cfr69_rho_meta_20261026/seed_s \
    --opponent d1 --count 4096 --workers 24 --root-batch 16 --fetch-batch 512 \
    --reps 16 --mode cached --draw gpu --seed 20268000 --compact-output \
    > "$out/d1_high_concurrency_confirmation.log" 2>&1
else
  # The deliberately bounded matched-window trial hit 180s with 3,616/4,096
  # roots saved. Finish those blocks via the existing resume path.
  timeout 90 "$py" scripts/benchmark_cfr69_p2_four_claim.py \
    --output "$out/d1_production_window" \
    --blueprint artifacts/cfr69_hybrid_both_20261026/snapshots/00013500i/average_policy \
    --snapshot artifacts/cfr69_rho_meta_20261026/seed_s \
    --opponent d1 --count 4096 --workers 8 --root-batch 32 --fetch-batch 512 \
    --reps 16 --mode cached --draw gpu --seed 20268000 --compact-output --index-start 65536 \
    > "$out/d1_production_window_resume.log" 2>&1
fi
date -u > "$out/followup_complete.txt"
