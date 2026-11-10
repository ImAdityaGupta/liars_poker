#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
mkdir -p artifacts/pbs55_weighted_overnight_20261107
for attempt in 1 2 3; do
  if /venv/main/bin/python -u scripts/run_pbs55_weighted_overnight.py >> artifacts/pbs55_weighted_overnight_20261107/runner.log 2>&1; then
    exit 0
  fi
  sleep 15
done
exit 1
