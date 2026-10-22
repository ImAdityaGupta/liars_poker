#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
run=artifacts/cfr69_guarded_lp_from_p22_20261021
parent=$(ps -eo pid,args | awk '$2 == "/venv/main/bin/python" && $3 == "-u" && $4 == "scripts/run_cfr69_guarded_first_response.py" {print $1}')
if [[ -z "$parent" ]]; then
  echo "No guarded LP trainer process found"
  exit 0
fi
kill -STOP "$parent"
mapfile -t children < <(pgrep -P "$parent" || true)
if (( ${#children[@]} )); then
  kill -STOP "${children[@]}"
fi
{
  echo "paused_utc=$(date -u --iso-8601=seconds)"
  echo "parent=$parent"
  printf 'children=%s\n' "${children[*]}"
} > "$run/pause_for_nested.txt"
ps -o pid,ppid,stat,etime,comm -p "$parent" "${children[@]}"
