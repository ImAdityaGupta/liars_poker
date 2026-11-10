#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
exec >> artifacts/pbs18_20261103/oracle_handoff.log 2>&1
exec 9> artifacts/pbs18_20261103/owner.lock
flock 9
/venv/main/bin/python -u scripts/pbs18_oracle_handoff.py
flock -u 9
exec 9>&-
bash scripts/start_pbs18_finalize_audit.sh
