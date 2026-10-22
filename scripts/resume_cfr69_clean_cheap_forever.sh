#!/usr/bin/env bash
set -uo pipefail
cd /root/liars_poker

# Each saved (root, menu option) value column is kept as a read-only memmap.
# The container's default soft limit of 1024 is reached after about seven
# iterations, while its hard limit permits a much larger descriptor budget.
ulimit -Sn 65536

run=artifacts/cfr69_guarded_first_response_clean_cheap_20261021
mkdir -p "$run"
rm -f "$run/SUPERVISOR_STOPPED"
export CFR69_RUN="$run"
export CFR69_FOREVER=1
export CFR69_RESUME=1
export CFR69_FIRST_ONLY_FROM=1
export CFR69_COLUMN_WORKERS=4

short_failures=0
while true; do
  started=$(date +%s)
  rm -f "$run/RESTARTING"
  /venv/main/bin/python -u scripts/run_cfr69_guarded_first_response.py \
    >> "$run/run.log" 2>&1
  rc=$?
  elapsed=$(( $(date +%s) - started ))
  printf '%s worker exited: code=%s uptime=%ss\n' "$(date -u +%FT%TZ)" \
    "$rc" "$elapsed" | tee -a "$run/supervisor.log"
  if (( elapsed < 300 )); then
    short_failures=$((short_failures + 1))
  else
    short_failures=0
  fi
  if (( short_failures >= 3 )); then
    touch "$run/SUPERVISOR_STOPPED"
    printf '%s three short failures; supervisor stopped\n' "$(date -u +%FT%TZ)" \
      | tee -a "$run/supervisor.log"
    exit 1
  fi
  touch "$run/RESTARTING"
  sleep 15
done
