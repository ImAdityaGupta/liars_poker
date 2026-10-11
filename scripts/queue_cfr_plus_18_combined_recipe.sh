#!/usr/bin/env bash
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON="$REPO/.venv/bin/python"
ARTIFACTS=/root/liars_poker/artifacts
SCHEDULES="$ARTIFACTS/cfr_plus_18_regret_schedules/main_20261005"
ABLATIONS="$ARTIFACTS/cfr_plus_18_neural_recipe_ablations/r4_s4_h2_hp2pt_ss_20261005-051513"
BENCHMARKS="$ARTIFACTS/recipe_efficiency_pilot_20261005"
RUN_ROOT=${1:-$ARTIFACTS/cfr_plus_18_combined_recipe/main_20261006}

mkdir -p "$BENCHMARKS" "$RUN_ROOT"
cd "$REPO"

complete() {
  local run=$1
  local target=$2
  [[ -f "$run/summary.json" ]] && jq -e --argjson target "$target" \
    '.status == "complete" and .iteration >= $target' "$run/summary.json" >/dev/null
}

echo "[$(date -u +%FT%TZ)] Waiting for P and both regret schedules"
deadline=$((SECONDS + 12 * 3600))
until complete "$ABLATIONS/P" 20000 && complete "$SCHEDULES/O_inverse" 17500 && \
      complete "$SCHEDULES/O_sqrt" 17500; do
  if (( SECONDS >= deadline )); then
    echo "Training did not finish within 12 hours; queue stopped" >&2
    exit 1
  fi
  if ! complete "$ABLATIONS/P" 20000 && \
     ! tmux has-session -t neural_recipe_18 2>/dev/null; then
    echo "P is incomplete and its supervisor stopped; queue stopped" >&2
    exit 1
  fi
  if { ! complete "$SCHEDULES/O_inverse" 17500 || \
       ! complete "$SCHEDULES/O_sqrt" 17500; } && \
     ! tmux has-session -t regret_schedule_18 2>/dev/null; then
    echo "A regret schedule is incomplete and its supervisor stopped" >&2
    exit 1
  fi
  sleep 60
done

for kind in o4 online current; do
  evaluations="$SCHEDULES/O_inverse/evaluations_${kind}.jsonl"
  until [[ -f "$evaluations" ]] && (( $(wc -l < "$evaluations") >= 35 )); do
    if (( SECONDS >= deadline )); then
      echo "Control evaluations did not finish within 12 hours" >&2
      exit 1
    fi
    if ! tmux has-session -t regret_schedule_18 2>/dev/null; then
      echo "Control evaluator stopped before finishing $kind" >&2
      exit 1
    fi
    sleep 60
  done
done

echo "[$(date -u +%FT%TZ)] Training complete; waiting for an idle GPU"
while [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -E '^[0-9]+$' || true)" ]]; do
  sleep 60
done

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [[ ! -s "$BENCHMARKS/gpu_18_call.json" ]]; then
  if ! timeout 1200 "$PYTHON" -u scripts/pilot_cfr_plus_traversal_batch_cuda.py \
    --spec 18 --call-averaging --roots 2048 --regret-capacity 1000000 \
    --batches 512 1024 2048 \
    --iterations 4 --output "$BENCHMARKS/gpu_18_call.json"; then
    echo "18-claim batch screen failed; retaining known-good batch 512" >&2
  fi
fi
selected_batch=512
if [[ -s "$BENCHMARKS/gpu_18_call.json" ]]; then
  selected_batch=$(jq -r '(.results | map(select(.status == "ok" and .gpu_peak_reserved_gib <= 13)) | min_by(.mean_iteration_s_after_warmup) | .batch) // 512' "$BENCHMARKS/gpu_18_call.json")
fi
if [[ -s "$BENCHMARKS/gpu_18_call.json" ]] && \
   ! jq -e '.results | any(.status == "ok")' "$BENCHMARKS/gpu_18_call.json" >/dev/null; then
  echo "No viable screened batch; retaining known-good batch 512" >&2
fi

if [[ ! -s "$BENCHMARKS/gpu_30_call.json" ]]; then
  if ! timeout 1200 "$PYTHON" -u scripts/pilot_cfr_plus_traversal_batch_cuda.py \
    --spec 30 --call-averaging --roots 512 --batches 256 512 1024 \
    --iterations 4 --output "$BENCHMARKS/gpu_30_call.json"; then
    echo "30-claim call-averaging screen failed; inspect output before a 30-claim run" >&2
  fi
fi
if [[ ! -s "$BENCHMARKS/gpu_30_sampled_call.json" ]]; then
  if ! timeout 1200 "$PYTHON" -u scripts/pilot_cfr_plus_traversal_batch_cuda.py \
    --spec 30 --roots 512 --batches 256 512 1024 \
    --iterations 4 --output "$BENCHMARKS/gpu_30_sampled_call.json"; then
    echo "30-claim sampled-call screen failed; inspect output before a 30-claim run" >&2
  fi
fi

available_kib=$(df -Pk "$RUN_ROOT" | awk 'NR == 2 {print $4}')
if (( available_kib < 8 * 1024 * 1024 )); then
  echo "Less than 8 GiB disk free; combined run not launched" >&2
  exit 1
fi
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -E '^[0-9]+$' || true)" ]]; then
  echo "GPU became busy again; combined run not launched" >&2
  exit 1
fi

echo "[$(date -u +%FT%TZ)] Starting combined 18-claim run at screened batch $selected_batch"
bash scripts/start_cfr_plus_18_combined_recipe.sh "$RUN_ROOT" \
  "$SCHEDULES/O_inverse" "$ABLATIONS" "$selected_batch"
sleep 10
if ! tmux has-session -t '=combined_recipe_18' 2>/dev/null; then
  echo "Combined run exited during launch; see $RUN_ROOT/supervisor.log" >&2
  exit 1
fi
echo "[$(date -u +%FT%TZ)] Queue finished; combined run is in tmux session combined_recipe_18"
