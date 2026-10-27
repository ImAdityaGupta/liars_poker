#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
cat artifacts/cfr69_rho_meta_20261026/status.json
tar -I 'zstd -T2 -3' -cf artifacts/cfr69_machine_benchmark_inputs.tar.zst \
  artifacts/cfr69_rho_meta_20261026/seed_s \
  artifacts/cfr69_rho_meta_20261026/frozen_s.json \
  artifacts/cfr69_hybrid_both_20261026/snapshots/00013500i/average_policy \
  artifacts/cfr69_hybrid_both_20261026/snapshots/00013500i/p1_tables.pt.zst \
  artifacts/cfr69_opening_rollout_bench_20261020/base_policy \
  artifacts/cfr69_opening_rollout_bench_20261020/j_policy \
  artifacts/cfr69_nested_meta_20261021/leaf_table_bj_16/hand_pairs.npy
sha256sum artifacts/cfr69_machine_benchmark_inputs.tar.zst
du -h artifacts/cfr69_machine_benchmark_inputs.tar.zst
