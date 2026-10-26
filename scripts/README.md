# Script map: neural CFR+ through Phase 11

`liars_poker/` owns reusable game, policy, traversal, training, and evaluation code. `scripts/` contains command-line drivers, one-off experiment arms, queue workers, dashboards, plotting, and VM operations. A script's presence here does not make its settings a maintained default. Do not infer the strongest recipe from an old script's CLI defaults; many results came from checkpoint forks and runtime overrides.

| Role | Entry points | Library implementation |
| --- | --- | --- |
| Core sampled neural CFR+ | `run_cfr_plus_18_target_order_cpu_overnight.py` (historical control), `run_cfr_plus_18_neural_o4_cpu.py` (18-claim/O4), `run_cfr_plus_30_5090.py`, `run_cfr_plus_69_sparse_adaptive.py` | `liars_poker/algo/deep_cfr_plus.py`, `liars_poker/algo/neural_cfr_plus_gpu.py`, `liars_poker/algo/cfr_plus_targets.py` |
| Reusable run setup | The 30- and 69-claim entry points above retain CLI, resume, snapshot and checkpoint orchestration | `liars_poker/training/cfr_plus_30.py`, `liars_poker/training/cfr_plus_69.py`, `liars_poker/training/cfr_plus_edge_budget.py` |
| O4 frozen average refit | `run_cfr_plus_18_neural_o4_cpu.py` retains `train`, `fit`, `eval` commands and historical import names | `liars_poker/training/average_policy_refit.py` owns frozen-input serialization, replay validation, fitting and policy publication |
| 69-claim evaluation | `evaluate_cfr_plus_69_depth1_call_queue.py`, `evaluate_cfr_plus_69_match_queue.py`, `evaluate_cfr69_current_recent.py` | `liars_poker/eval/` for reusable best-response and match logic |
| Queue, dashboard, plots | `queue_cfr_plus_69_edge_allocation.py`, `monitor_cfr_plus_69_sparse_adaptive.py`, `plot_cfr69_plateau_regret_fit_progress.py` and similar `queue_*`, `monitor_*`, `plot_*` files | Experiment operations and presentation, not training APIs |
| Historical experiments | Other `run_cfr_plus_18_*`, `run_cfr_plus_30_*`, `run_cfr69_*`, `pilot_*`, `smoke_*` files | Retained for reproducibility; see each experiment's report before reuse |

`cfr_plus_69_edge_budget.py` is a compatibility import path for the library controller. Old imports from `run_cfr_plus_18_neural_o4_cpu.py` and the 30/69 runners remain valid after the extraction. The 69-claim runner's default `full/2/2`, inverse-path regret weighting, and 24/6 fitting are **not** the tested late D8M recipe. See [the Phase 11 recipe and caveats](../docs/explainers/69_claim_neural_cfr_plus_recipe_and_lessons.md) and [the experiment index](../docs/experiments/README.md).

| Experiment phase | How to recognize its scripts | Status |
| --- | --- | --- |
| 1–4: six-/18-claim update diagnostics | `run_cfr_plus_18_*target*`, `*bridge*`, `*discount*`, `*clip*` | Historical controlled experiments; keep their CLI/config as published. |
| 5–8: 18-claim fitting and recipe | `*average_fit*`, `*neural_recipe_ablations*`, `*regret_fit*`, `run_cfr_plus_18_neural_o4_cpu.py` | O4 fitter moved to library; experiment-specific sweeps remain scripts. |
| 9: 30-claim scale-up | `run_cfr_plus_30_5090.py`, `run_cfr_plus_30_action_value_fork.py`, `evaluate_cfr_plus_30_*` | Main 30-claim recipe moved to library; follow-up forks/evaluators remain scripts. |
| 10–11: 69-claim expansion and large updates | `run_cfr_plus_69_sparse_adaptive.py`, `run_cfr69_*`, `cfr69_*`, `evaluate_cfr_plus_69_*` | Main 69-claim factory and edge controller moved to library; screen/fork/queue machinery remains scripts. |

This map stops at Phase 11. Nested/local-resolving work from Phase 12 is intentionally outside this reorganization. No historical script or artifact is removed.
