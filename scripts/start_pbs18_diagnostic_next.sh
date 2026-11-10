#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
exec >> artifacts/pbs18_20261103/diagnostic_next.log 2>&1
exec 9> artifacts/pbs18_20261103/owner.lock
flock 9
/venv/main/bin/python -u scripts/pbs18_oracle_audit.py
/venv/main/bin/python -u scripts/pbs18_search_audit.py --model artifacts/pbs18_20261103/capacity_rich/model.pt --out artifacts/pbs18_20261103/rich_depth4 --only block_average --depth 4 --exact-tail 6
/venv/main/bin/python -u scripts/train_pbs18_value_v2.py --uniform-loss --initialize artifacts/pbs18_20261103/capacity_rich/model.pt --steps 10000 --lr .0001 --out artifacts/pbs18_20261103/capacity_uniform
/venv/main/bin/python -u scripts/pbs18_search_audit.py --model artifacts/pbs18_20261103/capacity_uniform/model.pt --out artifacts/pbs18_20261103/capacity_uniform/eval --only block_average
