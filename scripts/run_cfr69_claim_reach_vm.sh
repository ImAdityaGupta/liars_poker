#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker
mkdir -p artifacts/claim_reach

/venv/main/bin/python -u scripts/measure_cfr69_claim_reach.py \
  --policy artifacts/cfr69_plateau_D8M_42752i/average_policy \
  --output artifacts/claim_reach/main100k.json \
  --games 100000 \
  --device cuda \
  --progress-games 5000 \
  > artifacts/claim_reach/main100k.log 2>&1

touch artifacts/claim_reach/main100k.DONE
