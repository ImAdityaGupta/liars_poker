#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
root=artifacts/cfr69_suffix_repeat_24m_20261018
mkdir -p "$root"
case "${1:-}" in
  train)
    if ! tmux has-session -t cfr69_suffix_24m_train 2>/dev/null; then
      tmux new-session -d -s cfr69_suffix_24m_train \
        "CFR69_FORK_TMPDIR=/dev/shm PYTHON=/venv/main/bin/python /venv/main/bin/python -u scripts/queue_cfr69_allocation_screen.py --root '$root' --recipes scripts/cfr69_suffix_repeat_24m_arms.json --start-iteration 46336 --block-iterations 64 --snapshot-iterations 64 --resume-each-arm --arm S8X2_K24 --arm S8X2_K24_B16 --arm S8X2_K24_L1 --arm S8X2_K24_B16_L1 >> '$root/rotation.log' 2>&1"
    fi
    ;;
  publisher)
    if ! tmux has-session -t cfr69_suffix_24m_publish 2>/dev/null; then
      tmux new-session -d -s cfr69_suffix_24m_publish \
        "/venv/main/bin/python -u scripts/publish_cfr69_allocation_screen.py --root '$root' --eval-host 152.160.36.243 --eval-port 10364 --ssh-key /root/.ssh/cfr69_lr_eval --eval-root /root/liars_poker/artifacts/cfr69_lr_screen_eval >> '$root/publisher.log' 2>&1"
    fi
    ;;
  *) echo 'Usage: start_cfr69_suffix_repeat_24m.sh train|publisher' >&2; exit 2 ;;
esac
