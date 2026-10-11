#!/usr/bin/env bash
set -euo pipefail

run=$1
target=${2:-17500}
marker="$run/O/policy_snapshots/$target/ONLINE_READY.json"
while [ ! -f "$marker" ]; do
  sleep 1
done
touch "$run/PAUSE"
printf 'Requested pause after O snapshot %s started\n' "$target"
