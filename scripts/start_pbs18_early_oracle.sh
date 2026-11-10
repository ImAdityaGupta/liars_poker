#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
exec >> artifacts/pbs18_20261103/early_oracle.log 2>&1
exec 9> artifacts/pbs18_20261103/owner.lock
flock 9
/venv/main/bin/python -m pytest tests/test_pbs18.py tests/test_pbs18_hidden.py tests/test_pbs18_training.py tests/test_pbs18_terminal_gpu.py tests/test_pbs18_search_audit.py tests/test_pbs18_value_v2.py tests/test_pbs18_tiny_reach.py tests/test_pbs18_terminal_cache.py -q -p no:cacheprovider
/venv/main/bin/python -u scripts/pbs18_oracle_audit.py --early --search-updates 256 --oracle-updates 1024 --model artifacts/pbs18_20261103/capacity_rich/model.pt --out artifacts/pbs18_20261103/early_oracle
