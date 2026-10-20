#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
python_bin=/venv/main/bin/python
root=/root/liars_poker/artifacts/cfr69_regret_weight_stage_a_20261015
eval_root=/root/liars_poker/artifacts/cfr69_lr_screen_eval
case ${1:-} in
smoke)
  mkdir -p "$root"
  for weighting in unit sqrt; do
    for target in 1 2; do
      "$python_bin" -u scripts/run_cfr_plus_69_sparse_adaptive.py \
        --run-dir "$root/smoke_zstd_$weighting" --smoke --max-iterations "$target" \
        --k-start 5 --k-end 5 --edge-target 1000 \
        --action-schedule 69 8 8 --regret-lr-mode fixed --regret-fixed-lr 0.0003 \
        --regret-record-weighting "$weighting" \
        --compressed-checkpoint --snapshot-iterations 500 --checkpoint-format zstd \
        --adaptive-traversal-batch \
        >> "$root/smoke_zstd_$weighting.log" 2>&1
    done
  done
  ;;
train)
  mkdir -p "$root"
  if ! tmux has-session -t cfr69_stage_a_train 2>/dev/null; then
    tmux new-session -d -s cfr69_stage_a_train "$python_bin -u scripts/queue_cfr69_allocation_screen.py --root '$root' --recipes scripts/cfr69_regret_weight_stage_a_arms.json --calibration artifacts/cfr69_allocation_calibration_20261014/calibration.json --edge-target 200000 --max-rounds 5 >> '$root/rotation.log' 2>&1"
  fi
  if ! tmux has-session -t cfr69_stage_a_publish 2>/dev/null; then
    tmux new-session -d -s cfr69_stage_a_publish "$python_bin -u scripts/publish_cfr69_allocation_screen.py --root '$root' --eval-host 152.160.36.243 --eval-port 10364 --ssh-key /root/.ssh/cfr69_lr_eval --eval-root '$eval_root' >> '$root/publisher.log' 2>&1"
  fi
  ;;
dashboard)
  if tmux has-session -t cfr69_calibration_dashboard 2>/dev/null; then
    tmux kill-session -t cfr69_calibration_dashboard
  fi
  tmux new-session -d -s cfr69_calibration_dashboard "$python_bin -u scripts/monitor_cfr69_allocation_calibration.py --root artifacts/cfr69_allocation_calibration_20261014 --training-root artifacts/cfr69_allocation_screen_20261014 --extra-training-root artifacts/cfr69_expansion_fit_screen_mirror_20261014 --extra-training-root '$root' --port 18783 >> artifacts/cfr69_allocation_calibration_20261014/dashboard.log 2>&1"
  ;;
*) echo 'Usage: start_cfr69_regret_weight_stage_a.sh smoke|train|dashboard' >&2; exit 2 ;;
esac
