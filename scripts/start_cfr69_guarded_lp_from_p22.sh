#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker

source_run=artifacts/cfr69_guarded_first_response_clean_cheap_20261021
run=artifacts/cfr69_guarded_lp_from_p22_20261021
worker=cfr69_guarded_lp_from_p22
dashboard=cfr69_guarded_clean_cheap_dashboard

if tmux has-session -t "$worker" 2>/dev/null; then
  echo "Guarded-LP continuation already running" >&2
  exit 2
fi
if [[ ! -d "$run" ]]; then
  /venv/main/bin/python scripts/fork_cfr69_first_response_lp.py \
    --source "$source_run" --dest "$run" --last-iteration 22
fi
tmux new-session -d -s "$worker" \
  "ulimit -Sn 65536; CFR69_RUN='$run' CFR69_FOREVER=1 CFR69_RESUME=1 CFR69_FIRST_ONLY_FROM=1 CFR69_COLUMN_WORKERS=4 CFR69_SOLVER=guarded_lp CFR69_LP_WORKERS=12 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /venv/main/bin/python -u scripts/run_cfr69_guarded_first_response.py >> '$run/run.log' 2>&1"

# Reuse the existing laptop tunnel and dashboard port for the active branch.
if tmux has-session -t "$dashboard" 2>/dev/null; then
  tmux kill-session -t "$dashboard"
fi
tmux new-session -d -s "$dashboard" \
  "/venv/main/bin/python -u scripts/monitor_cfr69_clean_cheap.py --run-root '$run' --port 18787 >> '$run/dashboard.log' 2>&1"
echo "Guarded-LP continuation started in $run; dashboard port 18787"
