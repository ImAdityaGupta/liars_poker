#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
mkdir -p artifacts/pbs55_seat_B_20261110
exec /venv/main/bin/python -u scripts/launch_pbs_seat_vm.py --arm B >>artifacts/pbs55_seat_B_20261110/launcher.log 2>&1
