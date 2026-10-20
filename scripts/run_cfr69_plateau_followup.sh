#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
root=artifacts/cfr69_plateau_forks_20261016
recipes=scripts/cfr69_plateau_fork_arms.json
python_bin=/venv/main/bin/python

"$python_bin" -u scripts/queue_cfr69_allocation_screen.py \
  --root "$root" --recipes "$recipes" --start-iteration 33000 --resume-each-arm \
  --arm D8M_L6 --arm D8M --arm D8M_W16
