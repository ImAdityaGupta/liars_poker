# 69 claims: frozen O4 fit steps and learning-rate schedule

## Question

The previous [weighting study](2026-10-16_00-44-33_69_claim_average_weights_and_plateau.md) held O4 at 5,000 warm-started steps per player, batch 16,384, and a cosine learning rate from `1e-3` to `1e-5`. That recipe came from an 18-claim study, not a 69-claim optimization. Could an aggressive LR restart or excessive/fewer fit steps be hiding a better average policy at the late 69-claim checkpoint?

This is an **offline average-policy test**, not a continuation of CFR+ training. All arms fit the same frozen strategy reservoir from the A2_L3_FORK iteration-30,000 checkpoint. Each starts from the same online average networks and Adam states, uses the current weighted cross-entropy objective and batch 16,384, and changes only the O4 schedule. Regret networks, traversal, Q, historical policies, and the reservoir are untouched.

## Design

| Cosine peak LR | Independently scheduled steps/player |
| --- | --- |
| `1e-3` | 1,000; 2,000; **5,000 existing control** |
| `3e-4` | 1,000; 2,000; 5,000 |
| `1e-4` | 1,000; 2,000; 5,000 |

Every cosine ends at `1e-5` on its **own final step**. The earlier 1,000/2,000 snapshots from a 5,000-step fit are not valid replacements: their LR had not decayed to the endpoint. The previously scored W/5,000/`1e-3` policy is the ninth arm and is reused without refitting. All eight new arms use the W fit seed 47017. Learning rates are logged in every training record and in each arm's ready metadata.

The trainer VM runs one fit and one depth-one CALL-leaf evaluation at a time. The screen uses 20,000 indexed games **per seat** for each arm, with seed 417 and the same game indices as the existing control, so comparisons use paired differences and paired 95% intervals. Do not declare a winner from overlapping marginal intervals. The 20,000-game screen shares games with the original weighting study; a promising arm needs fresh-game confirmation (different seed, about 65,000 games per seat) before adoption. No new VM was rented.

The run is `artifacts/cfr69_o4_schedule_sweep_20261016/` on the existing trainer, in tmux session `cfr69_o4_schedule_sweep`. Each arm's `fits/W/READY.json`, `fits/W/training.jsonl`, `evaluations/W/<steps>/summary.json`, and game rows are retained. The top-level `results.json` updates after every completed arm. The frozen multi-GB input is symlinked, not copied eight times. Launcher: `scripts/start_cfr69_o4_schedule_sweep.sh`; fitter and scorer: `scripts/run_cfr69_average_weight_study.py`; paired summary: `scripts/run_cfr69_o4_schedule_sweep.py`.

## Interpretation

- If a shorter, fully annealed fit beats 5,000 steps, the inherited fitting budget or schedule is a credible source of average-policy error. Compare weighted audit loss and paired responder score; lower training loss alone is not enough.
- If a lower peak helps at matched steps, the `1e-3` warm restart may be too aggressive at this checkpoint. If it loses only at short budgets, it may simply underfit.
- If all arms are close, these O4 fit choices do not explain the observed score plateau at this checkpoint. That does not prove averaging is perfect or rule out an effect at other checkpoints.
- Even a convincing frozen-fit win does not establish that repeated O4 publications caused the training plateau. Confirm on later checkpoints or a continuation with the chosen O4 recipe.

## Results: 20,000 matched games per seat

All eight fits and evaluations completed without a nonfinite retry. The existing W/5k/`1e-3` control was restricted to the same first 20,000 game indices; it scored 0.12997. Lower scores and negative paired differences are better. The error bars on the right plot are for **paired** candidate-minus-control differences, not differences inferred from the broad individual intervals.

![Frozen O4 schedule sweep: scores and paired differences](../../figures/cfr69_o4_schedule_sweep.png)

| Peak LR | Steps/player | Score | Paired difference from control (95% CI) |
| --- | ---: | ---: | ---: |
| `1e-3` | 1,000 | 0.12774 | -0.00224 [-0.00642, +0.00194] |
| `1e-3` | 2,000 | 0.12676 | -0.00322 [-0.00689, +0.00046] |
| `1e-3` | 5,000 | 0.12997 | Control |
| `3e-4` | 1,000 | 0.12995 | -0.00002 [-0.00437, +0.00432] |
| `3e-4` | 2,000 | **0.12567** | -0.00430 [-0.00854, -0.00006] |
| `3e-4` | 5,000 | 0.12908 | -0.00090 [-0.00377, +0.00198] |
| `1e-4` | 1,000 | 0.13209 | +0.00211 [-0.00247, +0.00670] |
| `1e-4` | 2,000 | 0.12895 | -0.00102 [-0.00542, +0.00337] |
| `1e-4` | 5,000 | 0.12599 | -0.00398 [-0.00807, +0.00010] |

The best screen score is the 2,000-step/`3e-4` fit. Its paired interval only just excludes zero. We inspected eight alternatives and used the same games for selection, so that interval is **not** independent confirmation of a real gain. The 5,000-step/`1e-4` result is nearly as good; its interval includes zero. Neither suggests a large improvement that would explain the whole late-training plateau.

At `1e-3` and `3e-4`, the 2,000-step fits scored better than their 5,000-step versions; at `1e-4`, 5,000 steps scored best. This pattern is consistent with a high-LR warm restart eventually disturbing the fit, but one fit seed and this approximate responder cannot establish that mechanism. It also shows why one cannot carry over the 18-claim 5,000-step budget unquestioned. A 1,000-step/`1e-4` fit appears too short in this screen.

Next, evaluate at least the 2,000-step/`3e-4` and 5,000-step/`1e-4` policies alongside the control on **fresh indexed games**, ideally around 65,000 per seat. Retain the current production O4 recipe until that confirmation. Even a confirmed frozen-fit improvement would need validation at other checkpoints before changing repeated O4 publications.

Numeric screen results, including individual intervals and paired counts: [`docs/data/cfr69_o4_schedule_sweep_20261016.json`](../../data/cfr69_o4_schedule_sweep_20261016.json).
