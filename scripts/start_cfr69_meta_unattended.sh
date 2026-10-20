#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
exec /venv/main/bin/python -u scripts/run_cfr69_meta_unattended.py \
  > /root/liars_poker/artifacts/cfr69_meta_20261020/unattended_8h.log 2>&1
