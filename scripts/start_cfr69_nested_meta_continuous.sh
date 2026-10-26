#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker

# Continue the established full-D1 nested meta recipe beyond M08.
# Each M_n adds R_(n-1) against the final M_(n-1) snapshot. Re-running this
# script resumes the incomplete stage from its existing checkpoints.
root=artifacts/cfr69_nested_meta_20261021
blueprint=artifacts/cfr69_opening_rollout_bench_20261020/base_policy
j_policy=artifacts/cfr69_opening_rollout_bench_20261020/j_policy
meta=${1:-9}
stop_after=${2:-999}
if (( meta < 4 )); then
  echo "Start at M04 or later; M01-M03 use their original launchers" >&2
  exit 2
fi
if (( stop_after < meta )); then
  echo "Final meta iteration must be at least the starting meta iteration" >&2
  exit 2
fi

while :; do
  free_bytes=$(df -B1 --output=avail /root/liars_poker | tail -n 1)
  if (( free_bytes < 5 * 1024 * 1024 * 1024 )); then
    echo "Pausing before M$meta: fewer than 5 GiB available on trainer" >&2
    exit 1
  fi
  printf -v tag 'm%02d' "$meta"
  previous=$((meta - 1))
  printf -v previous_tag 'm%02d' "$previous"
  previous_updates=2000
  if (( previous == 2 )); then previous_updates=1000; fi
  if (( previous >= 8 )); then previous_updates=$(( (previous - 4) * 1000 )); fi
  printf -v previous_final '%05d' "$previous_updates"
  source_snapshot=$root/solve_$previous_tag/snapshot_$previous_final
  if [[ ! -f "$source_snapshot/complete.json" ]]; then
    echo "Missing completed source snapshot $source_snapshot" >&2
    exit 1
  fi

  final_updates=2000
  solve_sampling=(--roots-per-player 131072000 --batch 32768 --microbatches-per-iteration 2)
  if (( meta >= 8 )); then
    final_updates=$(( (meta - 4) * 1000 ))
    five_batch_updates=$((final_updates - 3000))
    solve_sampling=(--batch 32768 --microbatch-schedule "2x1000,3x1000,4x1000,5x${five_batch_updates}")
  fi
  printf -v final_iteration '%05d' "$final_updates"
  echo "M$meta: source=$source_snapshot, final=$final_iteration, sampling=${solve_sampling[*]}"
  if [[ ${CFR69_NESTED_PLAN_ONLY:-0} == 1 ]]; then exit 0; fi

  table=$root/leaf_table_r${previous}_full_16
  solve=$root/solve_$tag
  evaluation=$root/evaluation_$tag
  mkdir -p "$table" "$solve" "$evaluation" "$root/snapshot_sweep"
  tmux respawn-window -k -t cfr69_nested_dashboard:0 \
    "/venv/main/bin/python -u scripts/monitor_cfr69_nested_meta.py --run-root $root --table-dir $table --solve-dir $solve --evaluation-dir $evaluation --port 18789"

  if [[ ! -f "$table/progress.json" ]]; then
    /venv/main/bin/python -u scripts/build_cfr69_nested_full_d1_column.py \
      --blueprint "$blueprint" --snapshot "$source_snapshot" \
      --base-table "$root/leaf_table_bj_16" --output "$table" \
      --reps 16 --initialize-only >> "$table/run.log" 2>&1
  fi
  if [[ ! -f "$table/metrics.json" ]]; then
    /venv/main/bin/python -u scripts/parallel_build_cfr69_nested_full_d1.py \
      --blueprint "$blueprint" --snapshot "$source_snapshot" \
      --base-table "$root/leaf_table_bj_16" --output "$table" \
      --reps 16 --workers 8 --checkpoint-every 5 \
      --responder-cache-size 8000 --reach-cache-size 200000 \
      --later-choice-cache-size 50000 \
      --draw-device cpu >> "$table/run.log" 2>&1
  fi

  extra_columns=()
  for ((r=1; r<=previous; r++)); do
    column=$root/leaf_table_r${r}_full_16/values.npy
    if [[ ! -f "$column" ]]; then
      echo "Missing opponent menu column $column" >&2
      exit 1
    fi
    extra_columns+=(--extra-column "$column")
  done
  if [[ ! -f "$solve/snapshot_$final_iteration/complete.json" ]]; then
    resume_args=()
    if [[ -f "$solve/checkpoint.pt" ]]; then resume_args+=(--resume); fi
    /venv/main/bin/python -u scripts/run_cfr69_nested_table_first.py \
      --blueprint "$blueprint" --table "$root/leaf_table_bj_16" \
      "${extra_columns[@]}" --output "$solve" \
      "${solve_sampling[@]}" --value-batch 500000 \
      --seed 778 --checkpoint-every 50 --log-every 5 \
      --snapshot-every 200 "${resume_args[@]}" \
      >> "$solve/run.log" 2>&1
  fi

  if [[ ! -f "$root/snapshot_sweep/score_${tag}_${final_iteration}_r8_g8192.json" ]]; then
    /venv/main/bin/python -u scripts/rescore_cfr69_nested_snapshots.py \
      --blueprint "$blueprint" --run-root "$root" --solve-dir "$solve" \
      --meta-iteration "$meta" --replicates 8 --games 8192 \
      --max-iteration "$((10#$final_iteration))" --snapshot-every 200 \
      >> "$root/snapshot_sweep/run_$tag.log" 2>&1
  fi
  if [[ ! -f "$evaluation/metrics.json" ]]; then
    /venv/main/bin/python -u scripts/evaluate_cfr69_nested_first.py \
      --blueprint "$blueprint" --j-policy "$j_policy" \
      --snapshot "$solve/snapshot_$final_iteration" --output "$evaluation" \
      --games 262144 --batch 2048 --seed 20261021 \
      --d1-replicates 64 --d1-games 8192 \
      >> "$evaluation/run.log" 2>&1
  fi
  /venv/main/bin/python -u scripts/promote_cfr69_nested_final_score.py \
    --trend "$root/snapshot_sweep/trend.json" \
    --metrics "$evaluation/metrics.json" --meta-iteration "$meta" \
    >> "$evaluation/run.log" 2>&1

  if (( meta >= stop_after )); then
    echo "Finished and evaluated M$meta; stopping before the next meta iteration"
    break
  fi
  meta=$((meta + 1))
done
