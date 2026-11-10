#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
exec >> artifacts/pbs18_20261103/final_verify.log 2>&1
exec 9> artifacts/pbs18_20261103/owner.lock
flock 9
/venv/main/bin/python -u scripts/pbs18_search_audit.py --model artifacts/pbs18_20261103/capacity_rich/model.pt --out artifacts/pbs18_20261103/verified_rich_depth6 --only block_average --depth 6 --exact-tail 6 --updates 256
/venv/main/bin/python -u scripts/verify_pbs18_policy_numpy.py --policy artifacts/pbs18_20261103/verified_rich_depth6/block_average_256.pt --out artifacts/pbs18_20261103/verified_rich_depth6/independent.json
/venv/main/bin/python -u scripts/pbs18_search_audit.py --model artifacts/pbs18_20261103/capacity_rich/model.pt --out artifacts/pbs18_20261103/sampled_rich_depth6 --only block_sample --depth 6 --exact-tail 6 --sample-updates 256 --seeds 32
