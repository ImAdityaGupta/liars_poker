#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
exec >> artifacts/pbs18_20261103/low_gap_checks.log 2>&1
exec 9> artifacts/pbs18_20261103/owner.lock
flock 9
/venv/main/bin/python -u scripts/pbs18_search_audit.py --model artifacts/pbs18_20261103/capacity_rich/model.pt --out artifacts/pbs18_20261103/low_gap_zero --only block_average --depth 6 --exact-tail 6 --updates 256 --zero-values
/venv/main/bin/python -u scripts/pbs18_search_audit.py --model artifacts/pbs18_20261103/iterative/round00/model.pt --out artifacts/pbs18_20261103/low_gap_round00 --only block_average --depth 6 --exact-tail 6 --updates 256
/venv/main/bin/python -u scripts/pbs18_search_audit.py --model artifacts/pbs18_20261103/iterative/round03/model.pt --out artifacts/pbs18_20261103/low_gap_round03 --only block_average --depth 6 --exact-tail 6 --updates 256
/venv/main/bin/python -u scripts/pbs18_search_audit.py --model artifacts/pbs18_20261103/capacity_uniform/model.pt --out artifacts/pbs18_20261103/low_gap_uniform --only block_average --depth 4 --exact-tail 6 --updates 256
