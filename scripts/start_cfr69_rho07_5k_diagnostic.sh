#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
mkdir -p artifacts/cfr69_rho07_5k_diagnostic_20261028
exec /venv/main/bin/python -u scripts/run_cfr69_rho07_5k_diagnostic.py >> artifacts/cfr69_rho07_5k_diagnostic_20261028/run.log 2>&1
