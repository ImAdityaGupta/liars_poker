#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker

run=artifacts/cfr69_guarded_lp_from_p22_20261021
session=cfr69_guarded_lp_from_p22

if tmux has-session -t "$session" 2>/dev/null; then
  echo "Stopping the current orchestrator so its LP workers can exit cleanly"
  tmux send-keys -t "$session" C-c
  for _ in $(seq 1 120); do
    if ! tmux has-session -t "$session" 2>/dev/null; then
      break
    fi
    sleep 1
  done
fi

if tmux has-session -t "$session" 2>/dev/null; then
  echo "Current session did not exit; leaving it untouched" >&2
  exit 1
fi

for _ in $(seq 1 60); do
  if ! pgrep -f '[s]olve_cfr69_guarded_lp_worker.py 24 ' >/dev/null; then
    break
  fi
  sleep 1
done
if pgrep -af '[s]olve_cfr69_guarded_lp_worker.py 24 '; then
  echo "P24 worker processes remain; refusing to launch duplicates" >&2
  exit 1
fi

completed=$(find "$run/roots" -name 'policy_P24.npy' | wc -l)
echo "Restarting P24 with highs-ds; retaining $completed already-saved roots"
tmux new-session -d -s "$session" \
  "cd /root/liars_poker; ulimit -Sn 65536; CFR69_RUN='$run' CFR69_FOREVER=1 CFR69_RESUME=1 CFR69_FIRST_ONLY_FROM=1 CFR69_COLUMN_WORKERS=4 CFR69_SOLVER=guarded_lp CFR69_LP_WORKERS=20 CFR69_LP_TIME_LIMIT=3600 CFR69_LP_METHOD=highs-ds OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /venv/main/bin/python -u scripts/run_cfr69_guarded_first_response.py >> '$run/run.log' 2>&1"
echo "P24 resumed with highs-ds and 20 workers; future meta iterations inherit these settings"
