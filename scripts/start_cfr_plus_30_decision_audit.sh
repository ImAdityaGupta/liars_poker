#!/usr/bin/env bash
set -euo pipefail

repo=/root/liars_poker
source_run=$repo/artifacts/cfr30_risk_guided_20261011
source_checkpoint=$source_run/latest_checkpoint.pt
root=$repo/artifacts/cfr30_decision_audit_20261011
key=/root/.ssh/liars_policy_sync_ed25519

test -f "$source_checkpoint"
test -f "$key"
mkdir -p "$root"

launch_publisher() {
    local arm=$1
    local run=$root/$arm
    local session=cfr30_decision_pub_$arm
    if ! tmux has-session -t "$session" 2>/dev/null; then
        tmux new-session -d -s "$session" \
            "cd '$repo' && '$repo/.venv/bin/python' -u scripts/publish_cfr_plus_30_snapshots.py --run-dir '$run' --host 77.104.167.149 --port 45409 --key '$key' --user root --destination-path /srv/cfr30_action_value_inbox --interval 60 --stop-when-training-complete >> '$run/publish.log' 2>&1"
    fi
}

run_arm() {
    local arm=$1
    local run=$root/$arm
    mkdir -p "$run"
    rm -f "$run/PAUSE"
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "$repo/.venv/bin/python" -u \
        "$repo/scripts/run_cfr_plus_30_action_value_fork.py" \
        --arm "$arm" --run-dir "$run" --source-checkpoint "$source_checkpoint" \
        --fork-training-minutes 5 --snapshot-minutes 30 \
        --stop-training-minutes 737 >> "$run/train.log" 2>&1 &
    local training_pid=$!
    sleep 10
    launch_publisher "$arm"
    wait "$training_pid"
    "$repo/.venv/bin/python" - "$run/summary.json" <<'PY'
import json
import sys
status = json.load(open(sys.argv[1]))["status"]
if status != "complete":
    raise SystemExit(f"Training stopped without completing: {status}")
PY
}

cd "$repo"
run_arm risk_control
run_arm risk_decision
