#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
mkdir -p artifacts/pbs18_20261103/main
exec >> artifacts/pbs18_20261103/main/run.log 2>&1
/venv/main/bin/python -m pytest tests/test_pbs18.py -q -p no:cacheprovider
exec flock -n artifacts/pbs18_20261103/owner.lock /venv/main/bin/python -u scripts/run_pbs18.py --out artifacts/pbs18_20261103/main --whole-game
