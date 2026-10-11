#!/usr/bin/env bash
set -euo pipefail
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
cd "$REPO"

if tmux has-session -t vm_overview 2>/dev/null; then
  tmux kill-session -t vm_overview
fi
tmux new-session -d -s vm_overview "REPO='$REPO' bash '$REPO/scripts/run_vm_overview_forever.sh'"
echo "VM overview monitor started in tmux session vm_overview on port 8765."
