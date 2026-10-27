#!/usr/bin/env bash
set -euo pipefail
key=/root/.ssh/cfr69_benchmark_publish
if [[ ! -f "$key" ]]; then
  ssh-keygen -q -t ed25519 -N '' -f "$key" -C cfr69-benchmark-publish
fi
cat "$key.pub"
