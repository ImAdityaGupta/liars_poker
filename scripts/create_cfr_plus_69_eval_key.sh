#!/usr/bin/env bash
set -euo pipefail

key=/root/.ssh/cfr69_lr_eval
install -d -m 700 /root/.ssh
if [[ ! -f $key ]]; then
  ssh-keygen -q -t ed25519 -N '' -f "$key"
fi
chmod 600 "$key"
cat "$key.pub"
