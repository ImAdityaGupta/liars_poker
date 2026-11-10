#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
mkdir -p artifacts/pbs69_20261105/match_benchmark
if tmux has-session -t pbs69_match_benchmark 2>/dev/null; then exit 1; fi
tmux new-session -d -s pbs69_match_benchmark '/venv/main/bin/python -u scripts/benchmark_pbs69_matches.py > artifacts/pbs69_20261105/match_benchmark/run.log 2>&1'
