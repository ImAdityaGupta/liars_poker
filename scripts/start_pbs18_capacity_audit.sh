#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
exec >> artifacts/pbs18_20261103/capacity_audit.log 2>&1
while pgrep -f '^/venv/main/bin/python -u scripts/pbs18_search_audit.py' >/dev/null; do sleep 5; done
exec 9> artifacts/pbs18_20261103/owner.lock
flock -n 9
/venv/main/bin/python -m pytest tests/test_pbs18_search_audit.py tests/test_pbs18_value_v2.py -q -p no:cacheprovider
if [ ! -f artifacts/pbs18_20261103/capacity_plain/model.pt ]; then
 /venv/main/bin/python -u scripts/train_pbs18_value_v2.py --plain --out artifacts/pbs18_20261103/capacity_plain
fi
/venv/main/bin/python -u scripts/pbs18_search_audit.py --model artifacts/pbs18_20261103/capacity_plain/model.pt --out artifacts/pbs18_20261103/capacity_plain/eval --only block_average
if [ ! -f artifacts/pbs18_20261103/capacity_rich/model.pt ]; then
 /venv/main/bin/python -u scripts/train_pbs18_value_v2.py --out artifacts/pbs18_20261103/capacity_rich
fi
/venv/main/bin/python -u scripts/pbs18_search_audit.py --model artifacts/pbs18_20261103/capacity_rich/model.pt --out artifacts/pbs18_20261103/capacity_rich/eval --only block_average
/venv/main/bin/python -u scripts/pbs18_search_audit.py --valid-ranges --out artifacts/pbs18_20261103/valid_ranges --only block_average
