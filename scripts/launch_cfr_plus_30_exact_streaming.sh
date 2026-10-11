#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker
POLICY_DIR="${1:-/root/liars_poker/policy}"
RUN_DIR="${2:-/root/liars_poker/artifacts/cfr30_exact_1110m}"
WORKERS_PER_SEAT="${3:-7}"
PYTHON=/root/liars_poker/.venv/bin/python

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p "$RUN_DIR"
if [ ! -f "$RUN_DIR/manifest.json" ]; then
  "$PYTHON" -u scripts/run_cfr_plus_30_exact_streaming.py prepare \
    --policy-dir "$POLICY_DIR" --output-dir "$RUN_DIR" --max-suffix-claims 20 \
    > "$RUN_DIR/prepare.log" 2>&1
fi

pids=()
for seat in 0 1; do
  for ((worker=0; worker<WORKERS_PER_SEAT; worker++)); do
    "$PYTHON" -u scripts/run_cfr_plus_30_exact_streaming.py worker \
      --policy-dir "$POLICY_DIR" --output-dir "$RUN_DIR" --max-suffix-claims 20 \
      --seat "$seat" --worker-index "$worker" --workers "$WORKERS_PER_SEAT" \
      > "$RUN_DIR/seat${seat}_worker${worker}.log" 2>&1 &
    pids+=("$!")
  done
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    failed=1
  fi
done

"$PYTHON" -u scripts/run_cfr_plus_30_exact_streaming.py status \
  --policy-dir "$POLICY_DIR" --output-dir "$RUN_DIR" --max-suffix-claims 20 \
  > "$RUN_DIR/status.json" 2>&1

if [ "$failed" -ne 0 ] || [ -e "$RUN_DIR/PAUSE" ]; then
  exit 1
fi

"$PYTHON" -u scripts/run_cfr_plus_30_exact_streaming.py finalize \
  --policy-dir "$POLICY_DIR" --output-dir "$RUN_DIR" --max-suffix-claims 20 \
  > "$RUN_DIR/finalize.log" 2>&1
