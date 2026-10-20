#!/usr/bin/env bash
set -euo pipefail

run_dir=${1:?run directory required}
max_iterations=${2:-1000}
python=${PYTHON_BIN:-/venv/main/bin/python}

mkdir -p "$run_dir"
{
  date -u '+started_utc=%Y-%m-%dT%H:%M:%SZ'
  printf 'max_iterations=%s\n' "$max_iterations"
  printf 'command=%s\n' "$python scripts/run_cfr_plus_30_5090.py --run-dir $run_dir --k-start 16384 --k-end 16384 --traversal-batch-size 1024 --regret-buffer-capacity 8000000 --lr-floor 1e-4 --snapshot-minutes 30 --max-iterations $max_iterations"
  hostname
  nvidia-smi --query-gpu=name,memory.total,driver_version,power.limit --format=csv
  "$python" -m pip show torch
  free -h
  df -h "$run_dir"
  sha256sum /root/liars_poker_source.tar.gz
} >> "$run_dir/launcher.log"

(
  while true; do
    nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,memory.used,power.draw,temperature.gpu \
      --format=csv,noheader >> "$run_dir/telemetry_${max_iterations}.csv"
    sleep 5
  done
) &
telemetry_pid=$!
trap 'kill "$telemetry_pid" 2>/dev/null || true' EXIT

started=$SECONDS
set +e
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$python" -u \
  scripts/run_cfr_plus_30_5090.py \
  --run-dir "$run_dir" --k-start 16384 --k-end 16384 \
  --traversal-batch-size 1024 --regret-buffer-capacity 8000000 --lr-floor 1e-4 \
  --snapshot-minutes 30 --max-iterations "$max_iterations" \
  >> "$run_dir/train.log" 2>&1
status=$?
set -e
{
  printf 'exit_code=%s\n' "$status"
  printf 'wall_s=%s\n' "$((SECONDS - started))"
  date -u '+ended_utc=%Y-%m-%dT%H:%M:%SZ'
} >> "$run_dir/launcher.log"
exit "$status"
