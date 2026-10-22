#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
root=artifacts/cfr69_nested_meta_20261021
mkdir -p "$root/snapshot_sweep"
exec /venv/main/bin/python -u scripts/rescore_cfr69_nested_snapshots.py \
  --blueprint artifacts/cfr69_opening_rollout_bench_20261020/base_policy \
  --run-root "$root" --replicates 64 --games 8192 \
  --snapshot-every 1000 --restore-original-eight \
  >> "$root/snapshot_sweep/run64_final.log" 2>&1
