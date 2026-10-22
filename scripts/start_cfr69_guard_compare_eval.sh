#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
name=cfr69_guard_compare_eval
if tmux has-session -t "$name" 2>/dev/null; then
  echo "$name already running"
  exit 1
fi
cat > /tmp/cfr69_guard_compare_eval_body.sh <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
solve=artifacts/cfr69_guard_compare_solve_20261020
source_run=artifacts/cfr69_guarded_first_response_v2_20261020
candidate=artifacts/cfr69_guard_objective_20261020_full
new_option=artifacts/cfr69_guard_compare_responder_20261020
for ((attempt=0; attempt<1440; attempt++)); do
  count=$(find "$solve/roots" -name comparison.json | wc -l)
  if [[ "$count" -eq 100 ]]; then break; fi
  sleep 15
done
count=$(find "$solve/roots" -name comparison.json | wc -l)
if [[ "$count" -ne 100 ]]; then echo "Only $count of 100 solves completed"; exit 1; fi
OPENBLAS_NUM_THREADS=1 /venv/main/bin/python -u -m scripts.audit_cfr69_guard_compare \
  --source "$source_run" --candidate "$candidate" --new-option "$new_option" \
  --solve "$solve" > "$solve/audit.log" 2>&1
for opponent in D1 J B; do
  if [[ "$opponent" == D1 ]]; then reps=64; games=16384; else reps=16; games=8192; fi
  out="artifacts/cfr69_guard_compare_eval_${opponent}_20261020_${reps}x${games}"
  mkdir -p "$out"
  OPENBLAS_NUM_THREADS=1 /venv/main/bin/python -u -m scripts.evaluate_cfr69_guard_compare \
    --source "$source_run" --candidate "$candidate" --solve "$solve" \
    --out "$out" --opponent "$opponent" --replicates "$reps" --games "$games" \
    > "$out/eval.log" 2>&1
  echo "$opponent evaluation complete"
done
echo "Guard comparison complete"
EOF
chmod +x /tmp/cfr69_guard_compare_eval_body.sh
tmux new-session -d -s "$name" \
  "bash /tmp/cfr69_guard_compare_eval_body.sh > artifacts/cfr69_guard_compare_solve_20261020/pipeline.log 2>&1"
tmux has-session -t "$name"
echo "Started $name"
