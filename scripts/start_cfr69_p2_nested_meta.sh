#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH="/root/liars_poker${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# Avoid costly transparent-huge-page compaction on this shared host. Set before
# NumPy imports; paired tables retain the exact same seeded random draws.
export NUMPY_MADVISE_HUGEPAGE=0

# Run only after M10 has been evaluated. This is a separate, resumable P2
# experiment: P2 follows B after its first reply, and P1's cut menu expands.
m10=artifacts/cfr69_nested_meta_20261021/evaluation_m10/metrics.json
if [[ ! -f "$m10" ]]; then
  echo "M10 final evaluation is incomplete: $m10" >&2
  exit 1
fi
root=artifacts/cfr69_p2_nested_meta_20261023
blueprint=artifacts/cfr69_opening_rollout_bench_20261020/base_policy
j_policy=artifacts/cfr69_opening_rollout_bench_20261020/j_policy
base_table=artifacts/cfr69_nested_meta_20261021/leaf_table_bj_16
table=$root/leaf_table_p1_base_16
mkdir -p "$root"

if [[ ! -f "$table/metrics.json" ]]; then
  /venv/main/bin/python -u scripts/build_cfr69_p2_leaf_table.py \
    --blueprint "$blueprint" --j-policy "$j_policy" \
    --base-table "$base_table" --output "$table" \
    --reps 16 --workers 8 --checkpoint-every 10 \
    >> "$root/base_table.log" 2>&1
fi

smoke=$root/smoke_solve
if [[ ! -f "$smoke/snapshot_00001/complete.json" ]]; then
  mkdir -p "$smoke"
  /venv/main/bin/python -u scripts/run_cfr69_p2_nested.py \
    --blueprint "$blueprint" --base-table "$base_table" \
    --p2-table "$table" --output "$smoke" \
    --batch 32 --microbatch-schedule 1x1 \
    --checkpoint-every 1 --snapshot-every 1 --log-every 1 \
    >> "$smoke/run.log" 2>&1
fi

meta=${1:-1}
stop_after=${2:-999}
while (( meta <= stop_after )); do
  free_bytes=$(df -B1 --output=avail /root/liars_poker | tail -n 1)
  if (( free_bytes < 4 * 1024 * 1024 * 1024 )); then
    echo "Pausing before P2 Q$meta: fewer than 4 GiB available" >&2
    exit 1
  fi
  printf -v tag 'q%02d' "$meta"
  solve=$root/solve_$tag
  eval=$root/evaluation_$tag
  mkdir -p "$solve" "$eval"
  extra_columns=()
  if (( meta > 1 )); then
    for ((prior=1; prior<meta; prior++)); do
      printf -v prior_tag 'q%02d' "$prior"
      prior_final=02000
      prior_snapshot=$root/solve_$prior_tag/snapshot_$prior_final
      if [[ ! -f "$prior_snapshot/complete.json" ]]; then
        echo "Missing P2 source $prior_snapshot" >&2
        exit 1
      fi
      column=$root/leaf_table_p1_d1_$prior_tag
      if [[ ! -f "$column/metrics.json" ]]; then
        native_source=scripts/native/cfr69_d1_score.cpp
        native_library=artifacts/cfr69_d1_score_pilot.so
        if [[ ! -f "$native_library" || "$native_source" -nt "$native_library" ]]; then
          g++ -O3 -std=c++17 -shared -fPIC -march=native \
            "$native_source" -o "$native_library"
        fi
        /venv/main/bin/python -u scripts/build_cfr69_p2_p1_d1_column.py \
          --blueprint "$blueprint" --snapshot "$prior_snapshot" \
          --base-table "$base_table" --output "$column" \
          --reps 16 --workers 8 --checkpoint-every 5 \
          --max-new-items-per-worker 256 \
          --fetch-mode gpu_features --choice-kernel native \
          --draw-buffer reuse --group-kernel native \
          --cache-mode reset --max-batch-histories 512 \
          >> "$column.run.log" 2>&1
      fi
      # Once D1(Q_prior) is available, optimize P1's opening and first
      # response against that frozen continuation and score complete games.
      # This is the main comparable Q diagnostic; the next Q solve starts
      # only after it is recorded. A completed metric makes this resumable.
      optimized_eval=$root/evaluation_$prior_tag/optimized_early_d1
      if (( prior == 1 )) && [[ ! -f "$optimized_eval/metrics.json" && \
          -f "$root/q01_frozen_d1_early_curve_20261024/snapshot_02000/metrics.json" ]]; then
        mkdir -p "$optimized_eval"
        cp "$root/q01_frozen_d1_early_curve_20261024/snapshot_02000/metrics.json" \
          "$optimized_eval/metrics.json"
      fi
      if [[ ! -f "$optimized_eval/metrics.json" ]]; then
        mkdir -p "$optimized_eval"
        restricted=$optimized_eval/restricted.json
        early_policy=$optimized_eval/restricted_policy_0.npz
        if [[ ! -f "$restricted" || ! -f "$early_policy" ]]; then
          /venv/main/bin/python -u scripts/audit_cfr69_q_restricted_value.py \
            --blueprint "$blueprint" --base-table "$base_table" \
            --p2-table "$table" --d1-column "$column/values.npy" \
            --snapshot "$prior_snapshot" --d1-only --output "$restricted" \
            >> "$optimized_eval/optimize.log" 2>&1
        fi
        /venv/main/bin/python -u scripts/audit_cfr69_q_d1_leaf_policy.py \
          --blueprint "$blueprint" --responder-snapshot "$prior_snapshot" \
          --defender-snapshot "$prior_snapshot" --early-policy "$early_policy" \
          --games 524288 --batch 2048 --seed 20261124 \
          --output "$optimized_eval/metrics.json" \
          >> "$optimized_eval/replay.log" 2>&1
      fi
      extra_columns+=(--extra-column "$column/values.npy")
    done
  fi
  final_updates=2000
  printf -v final '%05d' "$final_updates"
  schedule=2x1000,3x1000
  echo "P2 Q$meta: P1 menu B,J,Call plus $((meta - 1)) responders; $final_updates CFR+ updates"
  if [[ ! -f "$solve/snapshot_$final/complete.json" ]]; then
    resume=()
    if [[ -f "$solve/checkpoint.pt" ]]; then resume=(--resume); fi
    /venv/main/bin/python -u scripts/run_cfr69_p2_nested.py \
      --blueprint "$blueprint" --base-table "$base_table" \
      --p2-table "$table" "${extra_columns[@]}" \
      --output "$solve" --batch 32768 \
      --microbatch-schedule "$schedule" --value-batch 500000 \
      --checkpoint-every 50 --snapshot-every 200 --log-every 5 \
      "${resume[@]}" >> "$solve/run.log" 2>&1
  fi
  if [[ ! -f "$eval/metrics.json" ]]; then
    /venv/main/bin/python -u scripts/evaluate_cfr69_p2_fresh_p1_d1.py \
      --blueprint "$blueprint" --j-policy "$j_policy" \
      --p2-export "$solve/snapshot_$final" \
      --run-root artifacts/cfr69_nested_meta_20261021 \
      --output "$eval" --policies FIRST_B \
      --games 4096 --batch 2048 --seed "$((20261026 + meta))" \
      >> "$eval/run.log" 2>&1
  fi
  /venv/main/bin/python -u scripts/rescore_cfr69_p2_snapshots.py \
    --blueprint "$blueprint" --j-policy "$j_policy" \
    --run-root artifacts/cfr69_nested_meta_20261021 \
    --experiment-root "$root" --meta "$meta" \
    >> "$eval/checkpoint_curve.log" 2>&1
  if [[ ! -f "$eval/fixed/metrics.json" ]]; then
    /venv/main/bin/python -u scripts/evaluate_cfr69_p2_first_crossplay.py \
      --blueprint "$blueprint" --j-policy "$j_policy" \
      --m10-snapshot artifacts/cfr69_nested_meta_20261021/solve_m10/snapshot_06000 \
      --p2-snapshot "$solve/snapshot_$final" --output "$eval/fixed" \
      --games 8192 --batch 1024 --seed "$((20261100 + meta))" \
      >> "$eval/fixed.log" 2>&1
  fi
  meta=$((meta + 1))
done
