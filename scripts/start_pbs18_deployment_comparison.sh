#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
exec >> artifacts/pbs18_20261103/deployment_comparison.log 2>&1
exec 9> artifacts/pbs18_20261103/owner.lock
flock 9
export PYTHONUNBUFFERED=1
/venv/main/bin/python scripts/compare_pbs18_deployment.py
for depth in 4 6; do
  for mode in receding_average block_sample; do
    /venv/main/bin/python scripts/verify_pbs18_policy_numpy.py --policy artifacts/pbs18_20261103/deployment_comparison/d${depth}_${mode}_256.pt --out artifacts/pbs18_20261103/deployment_comparison/d${depth}_${mode}_256_independent.json
  done
done
