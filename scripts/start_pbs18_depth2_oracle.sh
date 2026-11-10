#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
exec >> artifacts/pbs18_20261103/depth2_matched_oracle.log 2>&1
exec 9> artifacts/pbs18_20261103/owner.lock
flock 9
export PYTHONUNBUFFERED=1
export PYTHONPATH=.
export CUBLAS_WORKSPACE_CONFIG=:4096:8
/venv/main/bin/python -m pytest -q -p no:cacheprovider tests/test_pbs18_matched_oracle.py tests/test_pbs18_hidden.py tests/test_pbs18_terminal_gpu.py
/venv/main/bin/python scripts/run_pbs18_depth2_oracle_benchmark.py
/venv/main/bin/python scripts/verify_pbs18_policy_numpy.py --policy artifacts/pbs18_20261103/depth2_matched_oracle/policy_0256.pt --out artifacts/pbs18_20261103/depth2_matched_oracle/independent_0256.json
/venv/main/bin/python scripts/report_pbs18_depth2_oracle.py
