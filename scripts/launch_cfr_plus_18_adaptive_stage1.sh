#!/usr/bin/env bash
set -euo pipefail

cd /root/liars_poker
python=/venv/main/bin/python
runner=scripts/run_cfr_plus_18_neural_recipe_ablations.py
output_root=artifacts/cfr_plus_18_adaptive_stage1
mkdir -p "$output_root"

case "${1:-}" in
  C)
    arm=O_inverse_P
    iterations=1000
    fit_device=cuda
    options=(--regret-schedule inverse --track-regret-fit-metrics)
    ;;
  A)
    arm=O_inverse_P_adaptive
    iterations=17500
    fit_device=cpu
    options=(--regret-controller --track-regret-fit-metrics)
    ;;
  *)
    echo 'Usage: launch_cfr_plus_18_adaptive_stage1.sh C|A' >&2
    exit 2
    ;;
esac

session="adaptive18_${1}"
if [[ "$1" == "A" ]]; then
  rm -f "$output_root/PAUSE"
  fitter_session=adaptive18_fitter
  if ! tmux has-session -t "$fitter_session" 2>/dev/null; then
    tmux new-session -d -s "$fitter_session" \
      "$python -u scripts/run_cfr_plus_18_neural_o4_cpu.py fit --arm O_inverse_P_adaptive --output-root $output_root --threads 6"
  fi
  options+=(--async-o4)
fi
tmux has-session -t "$session" 2>/dev/null && { echo "Session $session already exists" >&2; exit 1; }
tmux new-session -d -s "$session" \
  "cd /root/liars_poker && RECIPE_FIT_DEVICE=$fit_device $python -u $runner train --arm $arm --iterations $iterations --snapshot-every 500 --traversal-batch-size 2048 --output-root $output_root ${options[*]} > $output_root/${arm}_train.log 2>&1"

for kind in o4 online current; do
  eval_session="${session}_${kind}"
  tmux has-session -t "$eval_session" 2>/dev/null && continue
  tmux new-session -d -s "$eval_session" \
    "cd /root/liars_poker && $python -u $runner eval --arm $arm --kind $kind --output-root $output_root > $output_root/${arm}_${kind}_eval.log 2>&1"
done

echo "$session launched in $output_root"
