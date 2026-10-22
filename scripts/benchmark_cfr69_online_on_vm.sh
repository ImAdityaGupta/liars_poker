#!/usr/bin/env bash
# Briefly suspend the existing 5090 column builder, benchmark, then resume it.
set -euo pipefail
cd /root/liars_poker

mapfile -t workers < <(pgrep -f '^/venv/main/bin/python -u scripts/(parallel_build_cfr69_nested_full_d1|build_cfr69_nested_full_d1_column)\.py')
if [[ ${#workers[@]} -ne 9 ]]; then
  echo "Expected orchestrator and eight workers; found ${#workers[@]}. No pause performed." >&2
  exit 1
fi

resumed=0
resume_main() {
  if [[ $resumed -eq 0 ]]; then
    kill -CONT "${workers[@]}" || true
    resumed=1
    echo "Main R1 column builder resumed at $(date -u +%FT%TZ)"
    ps -o pid,stat,comm -p "$(IFS=,; echo "${workers[*]}")" || true
  fi
  if [[ -n ${watchdog:-} ]]; then kill "$watchdog" 2>/dev/null || true; fi
}
trap resume_main EXIT HUP INT TERM

# A disconnected benchmark shell cannot leave the main run suspended forever.
( sleep 480; kill -CONT "${workers[@]}" 2>/dev/null || true ) >/dev/null 2>&1 &
watchdog=$!
kill -STOP "${workers[@]}"
echo "Main R1 column builder suspended at $(date -u +%FT%TZ)"
ps -o pid,stat,comm -p "$(IFS=,; echo "${workers[*]}")"

root=artifacts/cfr69_online_response_gpu_20261022
mkdir -p "$root"
base=artifacts/cfr69_opening_rollout_bench_20261020/base_policy
j=artifacts/cfr69_opening_rollout_bench_20261020/j_policy
opening=artifacts/cfr69_meta_20261020/iteration_21/opening_policy.npy

if [[ ${CFR69_ONLINE_BENCH_MODE:-timing} == early_high_samples ]]; then
  echo "Early-root 16/64-rollout held-out check started at $(date -u +%FT%TZ)"
  timeout 180 /venv/main/bin/python -u scripts/run_cfr69_online_response_pilot.py \
    --blueprint "$base" --j-policy "$j" --opening "$opening" \
    --history 0 1 --output "$root/early_16_iter1000_hold64" --device cuda \
    --reps 16 --heldout-reps 64 --iterations 1000 --batch-size 32768 \
    | tee "$root/early_16_iter1000_hold64.log"
  exit 0
fi

if [[ ${CFR69_ONLINE_BENCH_MODE:-timing} == early_precise ]]; then
  echo "Early-root 1000-iteration held-out check started at $(date -u +%FT%TZ)"
  timeout 180 /venv/main/bin/python -u scripts/run_cfr69_online_response_pilot.py \
    --blueprint "$base" --j-policy "$j" --opening "$opening" \
    --history 0 1 --output "$root/early_4_iter1000_hold16" --device cuda \
    --reps 4 --heldout-reps 16 --iterations 1000 --batch-size 32768 \
    | tee "$root/early_4_iter1000_hold16.log"
  exit 0
fi

if [[ ${CFR69_ONLINE_BENCH_MODE:-timing} == heldout ]]; then
  echo "Early-root GPU benchmark started at $(date -u +%FT%TZ)"
  timeout 180 /venv/main/bin/python -u scripts/run_cfr69_online_response_pilot.py \
    --blueprint "$base" --j-policy "$j" --opening "$opening" \
    --history 0 1 --output "$root/early_4" --device cuda \
    --reps 4 --iterations 100 --batch-size 32768 \
    | tee "$root/early_4.log"

  echo "Middle-root held-out guard check started at $(date -u +%FT%TZ)"
  timeout 180 /venv/main/bin/python -u scripts/run_cfr69_online_response_pilot.py \
    --blueprint "$base" --j-policy "$j" --opening "$opening" \
    --history 10 20 --output "$root/mid_4_hold16" --device cuda \
    --reps 4 --heldout-reps 16 --iterations 100 --batch-size 32768 \
    | tee "$root/mid_4_hold16.log"
  exit 0
fi

echo "Late-root GPU benchmark started at $(date -u +%FT%TZ)"
timeout 180 /venv/main/bin/python -u scripts/run_cfr69_online_response_pilot.py \
  --blueprint "$base" --j-policy "$j" --opening "$opening" \
  --history 64 66 --output "$root/late_16" --device cuda \
  --reps 16 --iterations 100 --batch-size 32768 \
  | tee "$root/late_16.log"

echo "Middle-root GPU benchmark started at $(date -u +%FT%TZ)"
timeout 180 /venv/main/bin/python -u scripts/run_cfr69_online_response_pilot.py \
  --blueprint "$base" --j-policy "$j" --opening "$opening" \
  --history 10 20 --output "$root/mid_4" --device cuda \
  --reps 4 --iterations 100 --batch-size 32768 \
  | tee "$root/mid_4.log"
