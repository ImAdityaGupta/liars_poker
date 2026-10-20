#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker
root=/root/liars_poker/artifacts/cfr30_full_recursive_eval_20261011
inbox=/srv/cfr30_full_recursive_inbox
mkdir -p "$root/precise_evaluations" "$inbox"
tmux has-session -t cfr30_full_eval 2>/dev/null && exit 0
tmux new-session -d -s cfr30_full_eval \
  "cd /root/liars_poker && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 /venv/main/bin/python -u scripts/evaluate_cfr_plus_30_precise.py queue --incoming-root '$inbox' --output-root '$root' --device cuda --workers 4 --shards 90 --sweeps 58 --priority-arm full_recursive --extra-shards -1 --extra-round-shards 10 --extra-arm full_recursive >> '$root/precise_evaluations/queue.log' 2>&1"
