#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
exec >> artifacts/pbs18_20261103/early_oracle_small.log 2>&1
exec 9> artifacts/pbs18_20261103/owner.lock
flock 9
/venv/main/bin/python -u scripts/pbs18_oracle_audit.py --early --search-updates 64 --oracle-updates 128 --model artifacts/pbs18_20261103/capacity_rich/model.pt --out artifacts/pbs18_20261103/early_oracle_small
/venv/main/bin/python -u scripts/pbs18_search_audit.py --model artifacts/pbs18_20261103/capacity_rich/model.pt --out artifacts/pbs18_20261103/verified_rich_depth6_long --only block_average --depth 6 --exact-tail 6 --updates 1024
