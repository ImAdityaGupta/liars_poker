#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
exec >> artifacts/pbs18_20261103/sampled_receding.log 2>&1
exec 9> artifacts/pbs18_20261103/owner.lock
flock 9
export PYTHONUNBUFFERED=1
export PYTHONPATH=.
/venv/main/bin/python -m pytest -q tests/test_pbs18_search_audit.py tests/test_pbs18_hidden.py
for depth in 4 6; do
  /venv/main/bin/python scripts/compare_pbs18_deployment.py --out artifacts/pbs18_20261103/sampled_receding --depths "$depth" --modes receding_sample --seeds 64 --seed-batch 8 --solve-batch 8192
  /venv/main/bin/python scripts/verify_pbs18_policy_numpy.py --policy artifacts/pbs18_20261103/sampled_receding/d${depth}_receding_sample_256.pt --out artifacts/pbs18_20261103/sampled_receding/d${depth}_receding_sample_256_independent.json
done
echo 'Sampled per-action comparison and independent checks complete.'
