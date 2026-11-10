#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
mkdir -p artifacts/cfr69_m_tensor_precision_20261028
exec /venv/main/bin/python -u scripts/run_cfr69_m_tensor_precision.py >> artifacts/cfr69_m_tensor_precision_20261028/run.log 2>&1
