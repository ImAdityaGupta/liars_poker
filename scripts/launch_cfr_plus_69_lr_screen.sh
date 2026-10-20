#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 ROOT prefix | ROOT L1|L3|L10 PREFIX_RUN [STOP_TOTAL_MINUTES] [SNAPSHOT_CADENCE_MINUTES]" >&2
  exit 2
fi

root=$1
arm=$2
python_bin=${PYTHON:-python}
mkdir -p "$root"

if [[ $arm == prefix ]]; then
  mkdir -p "$root/prefix"
  "$python_bin" -u scripts/run_cfr_plus_69_sparse_adaptive.py \
    --run-dir "$root/prefix" --regret-lr-mode fixed --regret-fixed-lr 3e-4 \
    --stop-training-minutes 5 --snapshot-on-stop \
    2>&1 | tee -a "$root/prefix/train.log"
  exit "${PIPESTATUS[0]}"
fi

case "$arm" in
  L1) rate=1e-4 ;;
  L3) rate=3e-4 ;;
  L10) rate=1e-3 ;;
  *) echo "Unknown arm: $arm" >&2; exit 2 ;;
esac

if [[ $# -lt 3 ]]; then
  echo "The source prefix run is required" >&2
  exit 2
fi
prefix_run=$3
stop_total=${4:-65}
cadence_args=()
if [[ $# -ge 5 ]]; then
  cadence_args=(--snapshot-cadence-minutes "$5")
fi
mkdir -p "$root/$arm"
"$python_bin" -u scripts/run_cfr_plus_69_sparse_adaptive.py \
  --run-dir "$root/$arm" --fork-from "$prefix_run" \
  --regret-lr-mode fixed --regret-fixed-lr "$rate" \
  --snapshot-schedule-minutes 10 20 30 45 60 --snapshot-minutes 30 \
  --stop-training-minutes "$stop_total" \
  "${cadence_args[@]}" \
  2>&1 | tee -a "$root/$arm/train.log"
exit "${PIPESTATUS[0]}"
