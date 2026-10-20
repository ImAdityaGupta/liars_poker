#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker
root=/root/liars_poker/artifacts/cfr69_unit_weight_overnight_20261015
stage_root=/root/liars_poker/artifacts/cfr69_regret_weight_stage_a_20261015
eval_root=/root/liars_poker/artifacts/cfr69_lr_screen_eval
eval_ssh=(ssh -i /root/.ssh/cfr69_lr_eval -o BatchMode=yes -o ConnectTimeout=10 -p 10364 root@152.160.36.243)
exec >> "$root/a2_lr_drop_queue.log" 2>&1

echo "Waiting for W1-42 to complete its 20,000-iteration block: $(date -Is)"
while tmux has-session -t cfr69_w1_42_after_a3 2>/dev/null; do
  sleep 30
done

test "$(jq -r .iteration "$stage_root/W1-42/summary.json")" = 20000
test -f "$stage_root/W1-42/snapshots/00020000i/READY.json"
test "$(jq -r .iteration "$root/A2_L10/summary.json")" = 20000
test -f "$root/A2_L10/latest_checkpoint.pt.zst"
if tmux has-session -t cfr69_unit_a2_a3 2>/dev/null || tmux has-session -t cfr69_unit_overnight_train 2>/dev/null; then
  echo "Another overnight trainer is still running" >&2
  exit 1
fi

echo "Switching evaluator focus to W1-42 and A2_L3_FORK: $(date -Is)"
"${eval_ssh[@]}" "touch $eval_root/PAUSE_CALL_EVALUATOR"
status=
for _ in {1..300}; do
  status=$("${eval_ssh[@]}" "jq -r .status $eval_root/depth1_call/status.json" 2>/dev/null || true)
  [[ "$status" == paused ]] && break
  sleep 2
done
if [[ "$status" != paused ]]; then
  echo "Evaluator did not pause; fork was not started" >&2
  exit 1
fi
"${eval_ssh[@]}" "tmux kill-session -t cfr69_call_queue 2>/dev/null || true; rm -f $eval_root/PAUSE_CALL_EVALUATOR"
"${eval_ssh[@]}" "cd /root/liars_poker && bash scripts/start_cfr_plus_69_depth1_call_queue.sh $eval_root W1-42 A2_L3_FORK"

echo "Forking A2 at 20,000 iterations; training to 30,000 with LR 3e-4: $(date -Is)"
rm -f "$root/PAUSE"
/venv/main/bin/python -u scripts/queue_cfr69_allocation_screen.py \
  --root "$root" --recipes scripts/cfr69_unit_weight_overnight_arms.json \
  --calibration artifacts/cfr69_allocation_calibration_20261014/calibration.json \
  --edge-target 200000 --arm A2_L3_FORK --start-iteration 20000 \
  --block-iterations 2500 --snapshot-iterations 2500 --max-rounds 4

echo "A2 LR-drop fork finished: $(date -Is)"
