#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 6 ]]; then
  echo "Usage: $0 TRAIN_RUN ARM SSH_HOST SSH_PORT SSH_KEY EVAL_ROOT [--once]" >&2
  exit 2
fi

trainer_run=$1
arm=$2
ssh_host=$3
ssh_port=$4
ssh_key=$5
eval_root=$6
mode=${7:-loop}

if [[ ! $arm =~ ^[A-Za-z0-9_-]+$ ]] || [[ ! $eval_root =~ ^/[A-Za-z0-9_./-]+$ ]]; then
  echo 'Arm and remote root must use simple path characters' >&2
  exit 2
fi

ssh_opts=(-i "$ssh_key" -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=20 -p "$ssh_port")
scp_opts=(-i "$ssh_key" -o BatchMode=yes -o ConnectTimeout=10 -P "$ssh_port")
remote="root@$ssh_host"

publish_once() {
  ssh "${ssh_opts[@]}" "$remote" "mkdir -p '$eval_root/incoming/$arm' '$eval_root/training'" || return
  if [[ -f $trainer_run/summary.json ]]; then
    scp "${scp_opts[@]}" "$trainer_run/summary.json" "$remote:$eval_root/training/$arm.json.tmp" || return
    ssh "${ssh_opts[@]}" "$remote" \
      "mv '$eval_root/training/$arm.json.tmp' '$eval_root/training/$arm.json'" || return
  fi
  for ready in "$trainer_run"/snapshots/*/READY.json; do
    [[ -f $ready ]] || continue
    label=$(basename "$(dirname "$ready")")
    [[ $label =~ ^[0-9]+m$ ]] || continue
    final="$eval_root/incoming/$arm/$label"
    if ssh "${ssh_opts[@]}" "$remote" "test -f '$final/READY.json'"; then
      continue
    fi
    staging="$eval_root/incoming/$arm/.staging_$label"
    ssh "${ssh_opts[@]}" "$remote" "mkdir -p '$staging'" || return
    scp "${scp_opts[@]}" -r "$(dirname "$ready")/average_policy" "$remote:$staging/" || return
    scp "${scp_opts[@]}" "$ready" "$remote:$staging/READY.json" || return
    ssh "${ssh_opts[@]}" "$remote" \
      "test -f '$staging/average_policy/metadata.json' && mv '$staging' '$final'" || return
    echo "[published] $arm/$label"
  done
}

while true; do
  if ! publish_once; then
    echo '[publisher] transfer failed; retrying' >&2
    if [[ $mode == --once ]]; then
      exit 1
    fi
  fi
  if [[ $mode == --once ]]; then
    break
  fi
  sleep 15
done
