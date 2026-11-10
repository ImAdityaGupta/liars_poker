#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
exec >> artifacts/pbs18_20261104/oracle_probe.log 2>&1
exec 9> artifacts/pbs18_20261103/owner.lock
flock 9
export PYTHONUNBUFFERED=1 PYTHONPATH=. CUBLAS_WORKSPACE_CONFIG=:4096:8
/venv/main/bin/python scripts/probe_pbs18_round16_oracle.py
