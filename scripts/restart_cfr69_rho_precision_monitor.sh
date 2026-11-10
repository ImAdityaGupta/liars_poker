#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
exec /venv/main/bin/python -u scripts/monitor_cfr69_rho.py --root artifacts/cfr69_rho_meta_20261026 --port 18801
