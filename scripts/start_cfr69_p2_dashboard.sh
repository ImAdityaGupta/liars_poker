#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
exec /venv/main/bin/python -u scripts/monitor_cfr69_p2_nested_meta.py \
  --root artifacts/cfr69_p2_nested_meta_20261023 \
  --m10-evaluation artifacts/cfr69_nested_meta_20261021/evaluation_m10/metrics.json \
  --port 18790
