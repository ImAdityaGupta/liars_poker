#!/bin/bash
set -euo pipefail
cd /root/liars_poker
PYTHON=/venv/main/bin/python
ROOT=artifacts/cfr18e_ramp8m_20261027
THREADS=${1:-1}
BATCH=${2:-512}
test -f artifacts/cfr18e_smoke/checks.json
test -f artifacts/cfr18e_smoke/exact_evaluation.json
mkdir -p "$ROOT"
if ! tmux has-session -t cfr18e_dashboard 2>/dev/null; then
  tmux new-session -d -s cfr18e_dashboard "$PYTHON -u scripts/monitor_cfr18e_ramp8m.py --root $ROOT --port 18804 > $ROOT/dashboard.log 2>&1"
fi
if tmux has-session -t cfr18e_ramp8m 2>/dev/null; then
  echo 'Training session already exists; refusing duplicate launch.'
  exit 1
fi
tmux new-session -d -s cfr18e_ramp8m "$PYTHON -u scripts/supervise_cfr18e_ramp8m.py --root $ROOT --hours 20 --threads $THREADS --batch $BATCH > $ROOT/supervisor.log 2>&1"
echo "Started $ROOT with threads=$THREADS batch=$BATCH"
