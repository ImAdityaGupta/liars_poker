#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker

# Once the final M10 snapshot is durable, retire the open-ended launcher,
# finish M10 with the normal resumable recipe, and start the P2 loop.
old_launcher_pid=${1:?Pass the existing M-series launcher PID}
snapshot=artifacts/cfr69_nested_meta_20261021/solve_m10/snapshot_06000/complete.json
progress=artifacts/cfr69_nested_meta_20261021/solve_m10/progress.json
while [[ ! -f "$snapshot" ]] || ! grep -q '"status": "complete"' "$progress"; do
  sleep 10
done
sleep 5
if kill -0 "$old_launcher_pid" 2>/dev/null; then
  kill -KILL "$old_launcher_pid"
fi
while pgrep -f 'python -u scripts/rescore_cfr69_nested_snapshots.py' >/dev/null ||
      pgrep -f 'python -u scripts/evaluate_cfr69_nested_first.py' >/dev/null; do
  sleep 5
done
echo "M10 CFR+ complete; finishing its sweep and evaluation"
bash scripts/start_cfr69_nested_meta_continuous.sh 10 10
echo "M10 evaluated; starting three-claim P2 meta loop"
bash scripts/start_cfr69_p2_nested_meta.sh 1 999
