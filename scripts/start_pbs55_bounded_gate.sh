#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
exec /venv/main/bin/python -u scripts/check_pbs55_bounded_learning.py > artifacts/pbs55_learning_20261107/bounded_gate.log 2>&1
