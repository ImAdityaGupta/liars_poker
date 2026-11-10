#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
exec >> artifacts/pbs18_20261104/network_oracle_tail.log 2>&1
exec 9> artifacts/pbs18_20261103/owner.lock
flock 9
export PYTHONUNBUFFERED=1 PYTHONPATH=. CUBLAS_WORKSPACE_CONFIG=:4096:8
/venv/main/bin/python scripts/run_pbs18_depth2_oracle_benchmark.py --search-values network --model artifacts/pbs18_20261104/block_learning/round16/model.pt --out artifacts/pbs18_20261104/network_opening_oracle_tail
/venv/main/bin/python scripts/verify_pbs18_policy_numpy.py --policy artifacts/pbs18_20261104/network_opening_oracle_tail/policy_0256.pt --out artifacts/pbs18_20261104/network_opening_oracle_tail/independent_0256.json
/venv/main/bin/python scripts/report_pbs18_oracle_network.py
