#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker

old=artifacts/cfr69_guarded_first_response_v2_20261020
new=artifacts/cfr69_guarded_first_response_clean_cheap_20261021

# These columns depend only on the matching P22/B/J snapshots, fixed seeds,
# and the P22+B R0 responder. Never import R1 or later from the old run.
/venv/main/bin/python - "$old" "$new" <<'PY'
import json
import sys
from pathlib import Path

old, new = map(Path, sys.argv[1:])
a = json.loads((old / 'manifest.json').read_text())
b = json.loads((new / 'manifest.json').read_text())
for field in ('P22_sha256', 'B_sha256', 'J_sha256', 'panel_roots',
              'replicates_per_leaf_option'):
    if a[field] != b[field]:
        raise SystemExit(f'Input mismatch: {field}')
PY

copied=0
preserved=0
for root in "$old"/roots/c*_r*; do
  name=$(basename "$root")
  mkdir -p "$new/roots/$name"
  for option in B J R0; do
    src="$root/column_$option.npy"
    dst="$new/roots/$name/column_$option.npy"
    if [[ ! -f "$src" ]]; then
      echo "Missing fixed source column: $src" >&2
      exit 1
    fi
    if [[ -e "$dst" ]]; then
      preserved=$((preserved + 1))
      continue
    fi
    tmp="$dst.reuse.$$"
    cp "$src" "$tmp"
    mv -n "$tmp" "$dst"
    if [[ -e "$tmp" ]]; then rm -f "$tmp"; fi
    copied=$((copied + 1))
  done
done
echo "Fixed columns copied: $copied; existing new columns preserved: $preserved"
