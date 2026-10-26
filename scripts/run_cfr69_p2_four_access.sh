#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export NUMPY_MADVISE_HUGEPAGE=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
while tmux has-session -t cfr69_q_four_shared 2>/dev/null; do sleep 5; done
root=artifacts/cfr69_q_four_claim_pilot_20261024
echo 'Starting exact terminal shortcut checks'
/venv/main/bin/python -u scripts/benchmark_cfr69_p2_four_claim.py \
  --output "$root/terminal_verify" --count 16 --workers 1 --root-batch 4 \
  --mode cached --reps 4 --verify --terminal-shortcut > "$root/terminal_verify.log" 2>&1
/venv/main/bin/python -u scripts/benchmark_cfr69_p2_four_claim.py \
  --output "$root/terminal_4096" --count 4096 --workers 8 --root-batch 32 \
  --mode cached --reps 16 --terminal-shortcut > "$root/terminal_4096.log" 2>&1
for control in pure_b uniform_second; do
  extra=()
  if [[ "$control" = pure_b ]]; then
    extra+=(--snapshot artifacts/cfr69_p2_nested_meta_20261023/pure_b_first_reply)
  else
    extra+=(--second-range uniform)
  fi
  echo "Starting $control"
  /venv/main/bin/python -u scripts/benchmark_cfr69_p2_four_claim.py \
    --output "$root/$control" --count 4096 --workers 8 --root-batch 32 \
    --mode cached --reps 16 "${extra[@]}" > "$root/$control.log" 2>&1
done
g++ -O3 -std=c++17 -shared -fPIC -fopenmp scripts/native/cfr69_four_gather.cpp -o artifacts/cfr69_four_gather.so
echo 'Starting full-size host access'
/venv/main/bin/python -u scripts/benchmark_cfr69_p2_four_access.py \
  --output "$root/access" > "$root/access.log" 2>&1
