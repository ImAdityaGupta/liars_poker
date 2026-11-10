#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
exec >> artifacts/pbs18_20261103/cfr_avg_audit.log 2>&1
exec 9> artifacts/pbs18_20261103/owner.lock
flock 9
/venv/main/bin/python -m pytest tests/test_pbs18_cfr_avg.py -q -p no:cacheprovider
/venv/main/bin/python -u scripts/pbs18_search_audit.py --model artifacts/pbs18_20261103/capacity_rich/model.pt --out artifacts/pbs18_20261103/cfr_avg_depth2 --only block_average --depth 2 --exact-tail 4 --solver cfr_avg
/venv/main/bin/python -u scripts/pbs18_search_audit.py --model artifacts/pbs18_20261103/capacity_rich/model.pt --out artifacts/pbs18_20261103/cfr_avg_depth4 --only block_average --depth 4 --exact-tail 4 --solver cfr_avg
