#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker

run=artifacts/cfr69_guarded_lp_from_p22_20261021
root="$run/roots/c00_r04"
alternate_policy="$root/policy_P23_ds.npy"
alternate_summary="$root/lp_P23_ds.json"
production_policy="$root/policy_P23.npy"
production_summary="$root/lp_P23.json"
log="$run/lp_workers/P23/last_root_recovery.log"

while [[ ! -f "$alternate_policy" || ! -f "$alternate_summary" ]]; do
  if ! tmux has-session -t cfr69_lp_p23_root63_ds 2>/dev/null; then
    echo "$(date -u --iso-8601=seconds) alternate root solve exited without result" >> "$log"
    exit 1
  fi
  sleep 15
done

# The alternate worker has checked the saved menu guard. Publish both files
# atomically, retaining its method metadata and the separate originals.
if [[ ! -f "$production_policy" ]]; then
  cp "$alternate_policy" "$root/policy_P23.recovery.npy"
  mv "$root/policy_P23.recovery.npy" "$production_policy"
  cp "$alternate_summary" "$root/lp_P23.recovery.json"
  mv "$root/lp_P23.recovery.json" "$production_summary"
  echo "$(date -u --iso-8601=seconds) promoted highs-ds root (0,4) result" >> "$log"
fi

if ! tmux has-session -t cfr69_guarded_lp_from_p22 2>/dev/null; then
  tmux new-session -d -s cfr69_guarded_lp_from_p22 \
    "cd /root/liars_poker; ulimit -Sn 65536; CFR69_RUN='$run' CFR69_FOREVER=1 CFR69_RESUME=1 CFR69_FIRST_ONLY_FROM=1 CFR69_COLUMN_WORKERS=4 CFR69_SOLVER=guarded_lp CFR69_LP_WORKERS=12 CFR69_LP_TIME_LIMIT=3600 CFR69_LP_METHOD=highs-ipm OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /venv/main/bin/python -u scripts/run_cfr69_guarded_first_response.py >> '$run/run.log' 2>&1"
  echo "$(date -u --iso-8601=seconds) resumed main trainer after root recovery" >> "$log"
fi
