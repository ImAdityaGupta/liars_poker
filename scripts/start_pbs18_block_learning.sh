#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
mkdir -p artifacts/pbs18_20261104
exec >> artifacts/pbs18_20261104/block_learning.log 2>&1
exec 9> artifacts/pbs18_20261103/owner.lock
flock 9
export PYTHONUNBUFFERED=1 PYTHONPATH=. CUBLAS_WORKSPACE_CONFIG=:4096:8
/venv/main/bin/python -m pytest -q -p no:cacheprovider tests/test_pbs18_block_learning.py tests/test_pbs18_bootstrap.py tests/test_pbs18_hidden.py tests/test_pbs18_handoff_contract.py
/venv/main/bin/python scripts/run_pbs18_block_learning.py
