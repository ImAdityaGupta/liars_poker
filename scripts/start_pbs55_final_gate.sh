#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
exec /venv/main/bin/python -u scripts/check_pbs55_final_gate.py > artifacts/pbs55_learning_20261107/final_gate.log 2>&1
