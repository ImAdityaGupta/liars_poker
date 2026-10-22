#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker

run=artifacts/cfr69_guarded_first_response_clean_cheap_20261021
worker=cfr69_guarded_clean_cheap
dashboard=cfr69_guarded_clean_cheap_dashboard

if tmux has-session -t "$worker" 2>/dev/null; then
  echo "Clean cheap responder worker already running" >&2
  exit 2
fi
if [[ -e "$run/manifest.json" ]]; then
  echo "Run directory already contains a manifest; refusing to reuse it" >&2
  exit 2
fi
mkdir -p "$run"
tmux new-session -d -s "$worker" \
  "CFR69_RUN='$run' CFR69_FOREVER=1 CFR69_FIRST_ONLY_FROM=1 /venv/main/bin/python -u scripts/run_cfr69_guarded_first_response.py >> '$run/run.log' 2>&1"
tmux new-session -d -s "$dashboard" \
  "/venv/main/bin/python -u scripts/monitor_cfr69_clean_cheap.py --run-root '$run' --port 18787 >> '$run/dashboard.log' 2>&1"
echo "Clean cheap responder run started in $run; dashboard port 18787"
