#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker

run=artifacts/cfr69_guarded_lp_from_p22_20261021
mkdir -p "$run/lp_workers/P23"

# The original worker 3 is solving panel index 63. Its later indexes are
# independent roots and can be solved now by idle cores. It skips saved roots.
for index in 75 87 99; do
  session="cfr69_lp_p23_tail_${index}"
  if tmux has-session -t "$session" 2>/dev/null; then
    continue
  fi
  tmux new-session -d -s "$session" \
    "cd /root/liars_poker; CFR69_RUN='$run' CFR69_FIRST_ONLY_FROM=1 CFR69_LP_METHOD=highs-ipm CFR69_LP_TIME_LIMIT=3600 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= /venv/main/bin/python -u scripts/solve_cfr69_guarded_lp_worker.py 23 '$index' 100 from_previous >> '$run/lp_workers/P23/tail_${index}.log' 2>&1"
done
tmux ls | grep cfr69_lp_p23_tail
