#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root=artifacts/cfr69_q_four_solver_20261024
for threads in 20 32 64; do
  tag=final_micro3_threads${threads}
  echo "Starting $tag"
  /venv/main/bin/python -u scripts/benchmark_cfr69_p2_four_solver.py \
    --output "$root/$tag" --batch 32768 --microbatches 3 --parent-batch 524288 \
    --value-batch 2000000 --extra 8 --updates 6 --cached-opponent --threads "$threads" \
    > "$root/$tag.log" 2>&1
done
/venv/main/bin/python -u scripts/benchmark_cfr69_p2_four_solver.py \
  --output "$root/final_micro2_threads32" --batch 32768 --microbatches 2 --parent-batch 524288 \
  --value-batch 2000000 --extra 8 --updates 6 --cached-opponent --threads 32 --export \
  > "$root/final_micro2_threads32.log" 2>&1
/venv/main/bin/python -u scripts/check_cfr69_four_storage_solver.py \
  --library artifacts/cfr69_four_store.so --output "$root/checks_final" --cached-opponent \
  > "$root/checks_final.log" 2>&1
/venv/main/bin/python -u scripts/check_cfr69_four_real_storage.py > "$root/real_storage_check.log" 2>&1
mkdir -p "$root/streamed_resume"
cp -a "$root/streamed_column/column" "$root/streamed_resume/column"
/venv/main/bin/python -u scripts/benchmark_cfr69_p2_four_claim.py \
  --output "$root/streamed_resume" --count 32 --workers 2 --root-batch 8 \
  --reps 4 --verify --compact-output > "$root/streamed_resume.log" 2>&1
