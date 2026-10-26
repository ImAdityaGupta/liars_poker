#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
root=artifacts/cfr69_hybrid_both_20261026
mkdir -p "$root"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CFR69_FORK_TMPDIR=/dev/shm
if ! tmux has-session -t =cfr69_hybrid_both_dashboard 2>/dev/null; then
    tmux new-session -d -s cfr69_hybrid_both_dashboard "/venv/main/bin/python -u scripts/monitor_cfr69_neural_suffix.py --run $root --port 18800 --prefix-mode fullhybrid >> $root/dashboard.log 2>&1"
fi
if [[ ${1:-} != worker ]]; then
    if ! tmux has-session -t =cfr69_hybrid_both 2>/dev/null; then
        tmux new-session -d -s cfr69_hybrid_both "flock -n $root/run.lock bash scripts/start_cfr69_hybrid_both.sh worker >> $root/train.log 2>&1"
    fi
    exit 0
fi
while :; do
    set +e
    /venv/main/bin/python -u scripts/run_cfr69_neural_suffix.py \
        --run "$root" --prefix-mode p1 --hybrid-both \
        --b artifacts/cfr69_opening_rollout_bench_20261020/base_policy \
        --j artifacts/cfr69_opening_rollout_bench_20261020/j_policy \
        --m artifacts/cfr69_nested_meta_20261021/solve_m10/snapshot_06000 \
        --r artifacts/cfr69_r_meta_20261024/solve_r06/snapshot_02000 \
        --batch 128 --p2-batch 128 --batch-ceilings 2048 4096 \
        --eval-games 65536 --eval-batch 4096 --snapshot-interval 500
    code=$?
    set -e
    if [[ $code != 75 ]]; then exit "$code"; fi
    sleep 2
done
