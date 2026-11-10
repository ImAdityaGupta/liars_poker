#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
exec /venv/main/bin/python -u scripts/check_pbs55_early_teachers.py > artifacts/pbs55_learning_20261107/early_teachers.log 2>&1
