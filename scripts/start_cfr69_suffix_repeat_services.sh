#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
case "${1:-}" in
  publisher)
    root=artifacts/cfr69_suffix_repeat_fork_20261018
    if ! tmux has-session -t cfr69_suffix_repeat_publish 2>/dev/null; then
      tmux new-session -d -s cfr69_suffix_repeat_publish \
        "/venv/main/bin/python -u scripts/publish_cfr69_allocation_screen.py --root '$root' --eval-host 152.160.36.243 --eval-port 10364 --ssh-key /root/.ssh/cfr69_lr_eval --eval-root /root/liars_poker/artifacts/cfr69_lr_screen_eval >> '$root/publisher.log' 2>&1"
    fi
    ;;
  evaluator)
    root=artifacts/cfr69_lr_screen_eval
    if ! tmux has-session -t cfr69_call_queue 2>/dev/null; then
      rm -f "$root/PAUSE_CALL_EVALUATOR"
      tmux new-session -d -s cfr69_call_queue \
        "/venv/main/bin/python -u scripts/evaluate_cfr_plus_69_depth1_call_queue.py --root '$root' --continuous --batch-games 1000 --workers 8 --solver-cache-size 4 --continuous-block-games 5000 --arm S8X2_K24_EARLY >> '$root/depth1_call_queue.log' 2>&1"
    fi
    ;;
  dashboard)
    mkdir -p artifacts/cfr69_allocation_calibration_20261014
    tmux has-session -t cfr69_calibration_dashboard 2>/dev/null && tmux kill-session -t cfr69_calibration_dashboard
    tmux new-session -d -s cfr69_calibration_dashboard \
      "/venv/main/bin/python -u scripts/monitor_cfr69_allocation_calibration.py --root artifacts/cfr69_allocation_calibration_20261014 --training-root artifacts/cfr69_allocation_screen_20261014 --extra-training-root artifacts/cfr69_expansion_fit_screen_mirror_20261014 --extra-training-root artifacts/cfr69_regret_weight_stage_a_20261015 --extra-training-root artifacts/cfr69_unit_weight_overnight_20261015 --extra-training-root artifacts/cfr69_plateau_forks_20261016 --extra-training-root artifacts/cfr69_suffix_repeat_fork_20261018 --extra-training-root artifacts/cfr69_suffix_repeat_24m_20261018 --extra-training-root artifacts/cfr69_suffix_repeat_early_24m_20261018 --port 18783 >> artifacts/cfr69_allocation_calibration_20261014/dashboard.log 2>&1"
    ;;
  *) echo 'Usage: start_cfr69_suffix_repeat_services.sh publisher|evaluator|dashboard' >&2; exit 2 ;;
esac
