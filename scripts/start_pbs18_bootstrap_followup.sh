#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
exec >> artifacts/pbs18_20261103/bootstrap_followup.log 2>&1
exec 9> artifacts/pbs18_20261103/owner.lock
flock 9
export PYTHONUNBUFFERED=1
/venv/main/bin/python -m pytest tests/test_pbs18_search_audit.py tests/test_pbs18_hidden.py tests/test_pbs18_bootstrap.py -q
/venv/main/bin/python scripts/report_pbs18_deployment.py
/venv/main/bin/python scripts/diagnose_pbs18_replanning.py
/venv/main/bin/python scripts/run_pbs18_bootstrap.py
/venv/main/bin/python scripts/finish_pbs18_bootstrap.py
