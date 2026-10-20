#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker
overnight_root=/root/liars_poker/artifacts/cfr69_unit_weight_overnight_20261015
stage_root=/root/liars_poker/artifacts/cfr69_regret_weight_stage_a_20261015
eval_root=/root/liars_poker/artifacts/cfr69_lr_screen_eval
python_bin=/venv/main/bin/python
eval_ssh=(ssh -i /root/.ssh/cfr69_lr_eval -o BatchMode=yes -o ConnectTimeout=10 -p 10364 root@152.160.36.243)
exec >> "$stage_root/w1_42_followup.log" 2>&1

echo "Waiting for A2/A3 continuation to finish at 4B nominal edges: $(date -Is)"
while tmux has-session -t cfr69_unit_a2_a3 2>/dev/null; do
  sleep 30
done

for arm in A2_L10 A3_F48; do
  iteration=$(/venv/main/bin/python -c "import json; print(json.load(open('$overnight_root/$arm/summary.json')).get('iteration', 0))")
  if (( iteration < 20000 )); then
    echo "$arm ended at iteration $iteration, below the required 20000; refusing to start W1-42" >&2
    exit 1
  fi
done

checkpoint="$stage_root/W1-42/latest_checkpoint.pt.zst"
summary="$stage_root/W1-42/summary.json"
if [[ ! -f "$checkpoint" || ! -f "$summary" ]]; then
  echo "W1-42 resumable checkpoint or summary is missing" >&2
  exit 1
fi
iteration=$(/venv/main/bin/python -c "import json; print(json.load(open('$summary')).get('iteration', 0))")
if (( iteration < 2500 || iteration >= 20000 || iteration % 2500 != 0 )); then
  echo "W1-42 checkpoint must be aligned between iterations 2500 and 17500; found $iteration" >&2
  exit 1
fi
remaining_rounds=$(( (20000 - iteration) / 2500 ))

echo "A2/A3 reached 4B; switching CALL evaluator focus to W1-42: $(date -Is)"
"${eval_ssh[@]}" "touch $eval_root/PAUSE_CALL_EVALUATOR"
for _ in {1..60}; do
  status=$("${eval_ssh[@]}" "jq -r .status $eval_root/depth1_call/status.json" 2>/dev/null || true)
  [[ "$status" == paused ]] && break
  sleep 2
done
if [[ "${status:-}" != paused ]]; then
  echo "Evaluator did not reach a clean pause; leaving W1-42 queued but not starting" >&2
  exit 1
fi
"${eval_ssh[@]}" "tmux kill-session -t cfr69_call_queue 2>/dev/null || true; rm -f $eval_root/PAUSE_CALL_EVALUATOR"
"${eval_ssh[@]}" "cd /root/liars_poker && bash scripts/start_cfr_plus_69_depth1_call_queue.sh $eval_root W1-42"

echo "Resuming W1-42 from iteration $iteration toward 20000, snapshots every 2500: $(date -Is)"
rm -f "$stage_root/PAUSE"
"$python_bin" -u scripts/queue_cfr69_allocation_screen.py \
  --root "$stage_root" --recipes scripts/cfr69_regret_weight_stage_a_arms.json \
  --calibration artifacts/cfr69_allocation_calibration_20261014/calibration.json \
  --edge-target 200000 --arm W1-42 --start-iteration "$iteration" \
  --block-iterations 2500 --snapshot-iterations 2500 --max-rounds "$remaining_rounds" \
  >> "$stage_root/rotation.log" 2>&1

echo "W1-42 continuation finished at $(date -Is)"
