#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker

log=artifacts/cfr69_plateau_forks_20261016/cloudflared.log
if tmux has-session -t dash-public 2>/dev/null; then
  tmux kill-session -t dash-public
fi
tmux new-session -d -s dash-public \
  "cloudflared tunnel --no-autoupdate --protocol http2 --url http://127.0.0.1:18783 > '$log' 2>&1"
echo "Started public dashboard tunnel; URL will appear in $log"
