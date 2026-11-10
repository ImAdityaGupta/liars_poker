#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
exec >> artifacts/pbs18_20261103/targeted.log 2>&1
exec 9> artifacts/pbs18_20261103/owner.lock
flock 9
exec /venv/main/bin/python -u scripts/refine_pbs18_search_values.py
