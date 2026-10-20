#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker
root=artifacts/cfr69_plateau_forks_20261016/D8M
destination=/root/liars_poker/artifacts/cfr69_current_recent_20261018/policies
remote=root@152.160.36.243
ssh_options=(-i /root/.ssh/cfr69_lr_eval -o BatchMode=yes -o ConnectTimeout=15
             -o ServerAliveInterval=30 -p 10364)

ssh "${ssh_options[@]}" "$remote" "mkdir -p '$destination'"
for iteration in "$@"; do
    label=$(printf '%08di' "$iteration")
    source="$root/current_policy_observer/$label/current_policy"
    for attempt in $(seq 1 180); do
        if test -f "$root/current_policy_observer/$label/CURRENT_READY.json"; then
            break
        fi
        sleep 10
    done
    test -f "$root/current_policy_observer/$label/CURRENT_READY.json"
    test -f "$source/metadata.json"
    rsync -a --partial --append-verify --timeout=120 \
        -e "ssh -i /root/.ssh/cfr69_lr_eval -o BatchMode=yes -o ServerAliveInterval=30 -p 10364" \
        "$source/" "$remote:$destination/current_$label/"
done

for attempt in $(seq 1 180); do
    if test -f "$root/snapshots/00043520i/READY.json"; then
        break
    fi
    sleep 10
done
test -f "$root/snapshots/00043520i/READY.json"
rsync -a --partial --append-verify --timeout=120 \
    -e "ssh -i /root/.ssh/cfr69_lr_eval -o BatchMode=yes -o ServerAliveInterval=30 -p 10364" \
    "$root/snapshots/00043520i/average_policy/" "$remote:$destination/historical_00043520i/"
