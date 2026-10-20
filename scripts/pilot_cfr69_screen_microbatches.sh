#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
python_bin=/venv/main/bin/python
$python_bin -u scripts/smoke_cfr69_checkpoint_progress.py artifacts/cfr69_checkpoint_commit_smoke_20261014
$python_bin -u scripts/benchmark_cfr69_screen_microbatches.py --root artifacts/cfr69_allocation_screen_20261014 --output artifacts/cfr69_microbatch_pilot_20261014 --budget-seconds 240
