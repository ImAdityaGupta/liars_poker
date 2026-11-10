#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
mkdir -p artifacts/pbs55_learning_20261107
exec /venv/main/bin/python -u scripts/check_pbs55_learning_recipe.py > artifacts/pbs55_learning_20261107/pilot.log 2>&1
