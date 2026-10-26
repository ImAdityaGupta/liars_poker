#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export CFR69_FORK_TMPDIR=/dev/shm
RUN=artifacts/cfr69_neural_suffix_20261025
mkdir -p "$RUN"
if ! tmux has-session -t cfr69_neural_suffix_dashboard 2>/dev/null; then
  tmux new-session -d -s cfr69_neural_suffix_dashboard "/venv/main/bin/python -u scripts/monitor_cfr69_neural_suffix.py --run $RUN --port 18795 >> $RUN/dashboard.log 2>&1"
fi
while true; do
 set +e
 /venv/main/bin/python -u scripts/run_cfr69_neural_suffix.py \
 --run "$RUN" --b artifacts/cfr69_opening_rollout_bench_20261020/base_policy \
 --j artifacts/cfr69_opening_rollout_bench_20261020/j_policy \
 --m artifacts/cfr69_nested_meta_20261021/solve_m10/snapshot_06000 \
 --r artifacts/cfr69_r_meta_20261024/solve_r06/snapshot_02000 \
 --batch 16384 --p2-batch 65536 --eval-games 16384
 code=$?
 set -e
 if [ "$code" != 75 ]; then exit "$code"; fi
 echo 'Recovering from GPU OOM with smaller batches and the last complete checkpoint.'
done
