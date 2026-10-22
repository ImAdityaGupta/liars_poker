#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker

run=artifacts/cfr69_guarded_lp_from_p22_20261021
mkdir -p "$run/lp_workers/P24"

# Worker 9 of 20 is still on panel index 9. Its remaining four assigned
# roots can be solved in parallel. Candidate suffixes avoid target-file races
# if worker 9 eventually reaches one of these roots itself.
for index in 9 29 49 69 89; do
  if [[ "$index" == 9 ]]; then
    method=highs-ipm
    suffix=_rescue_ipm
    root=c08_r11
  else
    method=highs-ds
    suffix=_rescue_tail
    case "$index" in
      29) root=c05_r07 ;;
      49) root=c09_r30 ;;
      69) root=c07_r09 ;;
      89) root=c11_r19 ;;
    esac
  fi
  if [[ -f "$run/roots/$root/policy_P24.npy" ]]; then
    continue
  fi
  session="cfr69_p24_rescue_${index}"
  if tmux has-session -t "$session" 2>/dev/null; then
    continue
  fi
  tmux new-session -d -s "$session" \
    "cd /root/liars_poker; CFR69_RUN='$run' CFR69_FIRST_ONLY_FROM=1 CFR69_LP_METHOD='$method' CFR69_LP_TIME_LIMIT=3600 CFR69_LP_OUTPUT_SUFFIX='$suffix' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= /venv/main/bin/python -u scripts/solve_cfr69_guarded_lp_worker.py 24 '$index' 100 from_previous >> '$run/lp_workers/P24/rescue_${index}.log' 2>&1"
  echo "Started panel index $index ($root) with $method"
done

if ! tmux has-session -t cfr69_p24_rescue_watch 2>/dev/null; then
  tmux new-session -d -s cfr69_p24_rescue_watch \
    "cd /root/liars_poker; bash scripts/finish_cfr69_p24_tail_rescue.sh >> '$run/lp_workers/P24/rescue_watch.log' 2>&1"
fi
