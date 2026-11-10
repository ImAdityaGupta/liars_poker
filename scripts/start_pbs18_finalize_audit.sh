#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
exec >> artifacts/pbs18_20261103/finalize_audit.log 2>&1
exec 9> artifacts/pbs18_20261103/owner.lock
flock 9
/venv/main/bin/python -m pytest tests/test_pbs18*.py -q -p no:cacheprovider
/venv/main/bin/python -u scripts/verify_pbs18_policy_numpy.py --policy artifacts/pbs18_20261103/verified_rich_depth6_long/block_average_1024.pt --out artifacts/pbs18_20261103/verified_rich_depth6_long/independent.json
/venv/main/bin/python scripts/report_pbs18_convergence.py --bundle
