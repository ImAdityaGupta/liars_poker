#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker
export CUBLAS_WORKSPACE_CONFIG=:4096:8
/venv/main/bin/python scripts/smoke_pbs30_recipe_screen.py
/venv/main/bin/python scripts/run_pbs30_recipe_screen.py
