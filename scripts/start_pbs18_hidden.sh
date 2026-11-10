#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
mkdir -p artifacts/pbs18_20261103/hidden32
exec >> artifacts/pbs18_20261103/hidden32/run.log 2>&1
/venv/main/bin/python -m pytest tests/test_pbs18_hidden.py -q -p no:cacheprovider
exec flock -n artifacts/pbs18_20261103/owner.lock /venv/main/bin/python -u scripts/run_pbs18_hidden.py --source artifacts/pbs18_20261103/main --out artifacts/pbs18_20261103/hidden32 --seeds 8 --updates 32
