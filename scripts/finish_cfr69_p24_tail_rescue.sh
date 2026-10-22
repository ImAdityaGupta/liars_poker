#!/usr/bin/env bash
set -euo pipefail
cd /root/liars_poker

run=artifacts/cfr69_guarded_lp_from_p22_20261021
indices=(9 29 49 69 89)
roots=(c08_r11 c05_r07 c09_r30 c07_r09 c11_r19)
suffixes=(_rescue_ipm _rescue_tail _rescue_tail _rescue_tail _rescue_tail)

while true; do
  complete=0
  for slot in "${!indices[@]}"; do
    index="${indices[$slot]}"
    root="${roots[$slot]}"
    suffix="${suffixes[$slot]}"
    dir="$run/roots/$root"
    target="$dir/policy_P24.npy"
    alternate="$dir/policy_P24$suffix.npy"
    alternate_meta="$dir/lp_P24$suffix.json"
    if [[ ! -f "$target" && -f "$alternate" && -f "$alternate_meta" ]]; then
      # The alternate worker wrote metadata only after its in-table guard
      # check. Hard links publish without replacing a concurrent main result.
      if ln "$alternate" "$target" 2>/dev/null; then
        ln "$alternate_meta" "$dir/lp_P24.json" 2>/dev/null || true
        echo "$(date -u --iso-8601=seconds) published panel index $index ($root)"
      fi
    fi
    if [[ -f "$target" ]]; then
      complete=$((complete + 1))
    fi
  done

  if (( complete == ${#indices[@]} )); then
    if ! tmux has-session -t cfr69_guarded_lp_from_p22 2>/dev/null; then
      tmux new-session -d -s cfr69_guarded_lp_from_p22 \
        "cd /root/liars_poker; ulimit -Sn 65536; CFR69_RUN='$run' CFR69_FOREVER=1 CFR69_RESUME=1 CFR69_FIRST_ONLY_FROM=1 CFR69_COLUMN_WORKERS=4 CFR69_SOLVER=guarded_lp CFR69_LP_WORKERS=20 CFR69_LP_TIME_LIMIT=3600 CFR69_LP_METHOD=highs-ds OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /venv/main/bin/python -u scripts/run_cfr69_guarded_first_response.py >> '$run/run.log' 2>&1"
      echo "$(date -u --iso-8601=seconds) resumed main trainer after P24 rescue"
    else
      echo "$(date -u --iso-8601=seconds) all P24 targets saved; main trainer active"
    fi
    exit 0
  fi
  sleep 15
done
