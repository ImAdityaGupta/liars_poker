#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker
export PYTHONPATH=/root/liars_poker
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMPY_MADVISE_HUGEPAGE=0

root=artifacts/cfr69_p2_nested_meta_20261023
blueprint=artifacts/cfr69_opening_rollout_bench_20261020/base_policy
j_policy=artifacts/cfr69_opening_rollout_bench_20261020/j_policy
run_root=artifacts/cfr69_nested_meta_20261021
q01="$root/solve_q01/snapshot_02000"
q02="$root/solve_q02/snapshot_02000"
cross="$root/cross_attack_q01_q02_20261024"

for meta in q01 q02; do
  if [[ ! -f "$root/evaluation_$meta/checkpoint_curve/progress.json" ]] ||
     ! grep -q '"status": "complete"' "$root/evaluation_$meta/checkpoint_curve/progress.json"; then
    echo "High-precision curve for $meta is incomplete" >&2
    exit 1
  fi
done

mkdir -p "$cross"
/venv/main/bin/python -u scripts/analyze_cfr69_q01_q02_attack_openings.py \
  --blueprint "$blueprint" --q01 "$q01" --q02 "$q02" \
  --output "$cross/attack_openings.json" > "$cross/attack_openings.log" 2>&1

for defender in q01 q02; do
  if [[ "$defender" == q01 ]]; then
    defender_snapshot=$q01
    attacker_snapshot=$q02
    attacker=q02
  else
    defender_snapshot=$q02
    attacker_snapshot=$q01
    attacker=q01
  fi
  output="$cross/${defender}_vs_${attacker}_d1"
  if [[ -f "$output/metrics.json" ]]; then
    continue
  fi
  /venv/main/bin/python -u scripts/evaluate_cfr69_p2_fresh_p1_d1.py \
    --blueprint "$blueprint" --j-policy "$j_policy" \
    --p2-export "$defender_snapshot" --responder-export "$attacker_snapshot" \
    --run-root "$run_root" --output "$output" --policies FIRST_B \
    --games 524288 --batch 2048 --seed 20261124 \
    > "$cross/${defender}_vs_${attacker}_d1.log" 2>&1
done
