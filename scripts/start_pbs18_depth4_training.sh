#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
exec >> artifacts/pbs18_20261103/depth4_training.log 2>&1
exec 9> artifacts/pbs18_20261103/owner.lock
flock 9
exec /venv/main/bin/python -u scripts/refine_pbs18_search_values.py --out artifacts/pbs18_20261103/targeted_depth4 --choose-best-depth4-from artifacts/pbs18_20261103/targeted --collect-depth 4 --search-updates 256 --skip-factorial --rounds 4 --cap 4096
