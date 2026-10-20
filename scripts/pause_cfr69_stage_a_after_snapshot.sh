#!/usr/bin/env bash
set -euo pipefail
root=/root/liars_poker/artifacts/cfr69_regret_weight_stage_a_20261015
ready="$root/W1-8/snapshots/00000500i/READY.json"
while [[ ! -f "$ready" ]]; do
  sleep 0.2
done
touch "$root/PAUSE"
