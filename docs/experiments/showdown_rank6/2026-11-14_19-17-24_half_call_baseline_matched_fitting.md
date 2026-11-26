# Matched fitting: CALL versus half CALL / one-action baseline

## Question

Does a fixed, more informative residual offset make PBS values easier to learn?
The preceding [ply-4 screen](2026-11-14_18-06-11_ply4_supervision_study.md)
found that a calibrated mixture of immediate CALL and best-action-then-forced-CALL
substantially reduced raw P2 baseline error. The user requested **alpha = 0.5**
for a cleaner method and a matched fitting comparison before any baseline-only
search experiment. No baseline-only search or production learning is started here.

## Two matched arms

- **CALL:** exact immediate-CALL value plus a learned correction.
- **Half mixture:** `0.5 * CALL + 0.5 * best-action-then-CALL`, plus a correction.

For the second component, the player to act chooses the best CALL or legal raise
against an opponent forced to CALL every raise. Each action depends on the
acting player's own hand and the blocker-corrected public range, never the
opponent's actual hand. Both value heads are evaluated under that same policy.
The calculation supports either actor and returns fixed P1/P2 heads.

**Both arms receive identical features**, including exact CALL and the half
mixture. This isolates the residual offset; the CALL arm can also learn to use
the additional feature. Both use B12's augmented-density representation and
512-wide dense trunk, with an extra 492 baseline inputs: 3,156 inputs total.
Their initial learned parameters are asserted bitwise identical within each seed.
Initial output is each arm's own baseline because the final linear layer is zero.
The existing bounded, zero-sum head projection is unchanged.

This comparison is deliberately not a test of whether adding features alone
helps the original 2,664-input network. Frozen warm B12 is reported for context,
not as a matched training-budget control.

## Data, fitting and selection

Frozen B12 replay plus the 953 fresh opening-frontier labels from the prior
study, including the 129 early positions upgraded to 4,096 teacher iterations.
Opening-root rows at ply 0 are excluded because the four-ply opening does not
query the value network there. Actual later leaf positions are retained.

- Whole-public-history split: hash buckets 2-7 train, 0 calibration, 1 test.
- Training: 80% historical replay with its age/count weights, 20% fresh labels.
- Calibration objective: 50% historical, 50% fresh, with fresh claim-cost and
  query-kind balancing as in the prior study.
- Per-hand loss weights: 90% actual posterior, 10% counterfactual coverage.
- Two seeds: 141920 and 141921. Identical sampled minibatches within each pair.
- **20,000 updates per model**, batch 1,024; fresh Adam; Huber beta 0.1.
- LR starts at 1e-4 and decays smoothly to 5e-5 over the fixed budget.
- Calibration every 500 updates; no early stopping. Select the checkpoint with
  lowest calibration objective and also report the final 20k checkpoint.
- Final test is evaluated after fitting and never selects updates or alpha.

The final-test panel was already examined in prior diagnostics: this is a
matched follow-up, not a new independent confirmation dataset. Teachers remain
approximate; lower regression error does not establish stronger gameplay.

## Efficiency and checks

GPU B58333403 only, RTX 5090, proxy SSH29368. Production B12 PAUSE retained;
A55757575 remains stopped with disk retained. Initial GPU idle and 75GiB free.
Exclusive GPU lock held for the finite worker. Baselines, common features,
hand weights and projection marginals are precomputed once for the frozen data.
Cached and direct inference must agree before fitting. This cache is valid for
fixed training inputs; a search must refresh its baseline as beliefs change.

Two correctness tests pass locally and on the VM:

1. Explicit joint-payoff enumeration agrees for both actors, sparse ranges,
   blockers, unequal hand counts, and final-claim CALL-only roots.
2. Both arms have identical parameters/features; zero-residual values match
   the intended offsets and cached inference matches direct inference.

Sources: `scripts/pbs_half_call_baseline.py`,
`scripts/run_pbs_half_baseline_fit.py`, `tests/test_pbs_half_call_baseline.py`.
Artifacts: `artifacts/pbs_half_baseline_fit_20261114/` on GPU B.
Status: `status.json`, `events.jsonl`, `results.json`, `runner.log`.
Four fits launched at approximately19:17UTC on14November. Compact selected and
final networks are saved; production checkpoints and replay are untouched.

## Results

**Complete at19:25:55UTC. The fixed-half residual offset wins this matched
regression comparison in both seeds. No production policy was replaced.**

Data split:89,115 training rows,15,537 calibration rows,14,964 final-test rows.
Fresh subsets:708/118/127 respectively. Feature preparation and inference
parity passed; direct versus cached inference agreed within the2e-6 gate.

### Held-out accuracy

The following averages squared errors over the two fixed seeds, then takes the
square root. These are value RMSEs, not win rates or exploitability.

| Final-test group | CALL offset | Half-mixture offset | Relative RMSE reduction |
|---|---:|---:|---:|
| Fresh ply4, both heads | 0.09628 | **0.08106** | **15.8%** |
| Fresh ply4, P1 | 0.06675 | **0.04940** | **26.0%** |
| Fresh ply4, P2 | 0.11867 | **0.10345** | **12.8%** |
| Historical ply4, both heads | 0.11897 | **0.09993** | 16.0% |
| Historical ply6, both heads | 0.14298 | **0.11757** | 17.8% |
| Historical ply8, both heads | 0.09419 | **0.07234** | 23.2% |
| Historical ply10, both heads | 0.06984 | **0.04676** | 33.0% |

Paired bootstrap resamples whole public histories, not individual hands or
correlated PBS rows. On the127 fresh test histories, half-minus-CALL differences:

| Heads | RMSE difference | 95% interval |
|---|---:|---:|
| Both | -0.01521 | [-0.02185,-0.00851] |
| P1 | -0.01735 | [-0.02382,-0.01043] |
| P2 | -0.01522 | [-0.02476,-0.00616] |

These intervals condition on the two training seeds, frozen approximate
teachers and previously inspected test panel. They are not intervals for
whole-game strength or variability across arbitrary future training runs.

### Learning speed and checkpoint selection

| Seed / arm | Selected update | Fresh test RMSE | Final20k fresh RMSE | Fit seconds |
|---|---:|---:|---:|---:|
| 141920 CALL | 19,500 | 0.09670 | 0.09778 | 127.3 |
| 141920 half | 19,500 | **0.08195** | **0.08309** | 127.0 |
| 141921 CALL | 16,500 | 0.09586 | 0.09564 | 125.5 |
| 141921 half | 18,500 | **0.08017** | **0.08010** | 124.4 |

The fixed final20k comparison gives0.09671 versus0.08160: the benefit is not
dependent on selecting different checkpoints. At500 updates, half's calibration
objective is0.10824/0.10944, already close to CALL's eventual0.10592/0.10475.
At5,000 updates, half reaches0.09337/0.09257, better than CALL anywhere within
its20k budget. Both curves flatten substantially, but this finite screen does
not identify their ultimate large-compute limits.

All four fits, common feature preparation and scoring took **509.5seconds
(8.49minutes)**. Precomputed common features occupy about1.4GiB on the GPU;
the two offsets have essentially identical fitting cost. This timing excludes
the earlier cost of collecting and labelling the frozen data. It also does not
measure the new baseline's overhead inside a live search.

### Comparison with mature B12

Frozen B12 scores0.11780 on these fresh ply4 targets, with P1/P2 errors
0.06583/0.15304. Both new cold models improve on that particular panel.
However B12 is better on historical ply4/6/8:0.08256/0.08829/0.06458 versus
half's0.09993/0.11757/0.07234. Original B12 may have trained on historical test
rows; it also has much more lifetime training. This is contextual evidence,
not a fair cold-versus-warm contest or a reason to replace B12 immediately.

### Interpretation

The half baseline helps the learned correction under a controlled comparison,
including positions later than ply4. Since both arms received the same extra
baseline inputs, the advantage cannot be explained solely by one arm having
more features or parameters. It is also not explained by different minibatches,
a fitted alpha, one fortunate training seed, or checkpoint selection alone.

This supports using fixed alpha0.5 as the candidate offset for a subsequent
learning/search test. It does **not** establish that the resulting recursive
policy is stronger: leaf targets remain approximate, and search changes the
PBS distribution the network encounters. No claim is made that baseline-only
leaves converge to full-game equilibrium as local CFR iterations increase.

Deployment needs a matching grouped inference path that computes the baseline
using current beliefs and caches only the learned correction appropriately.
This experiment adds a separately loadable experimental model and tests; it
does not silently switch existing search engines, whose CALL-offset service
would otherwise be inconsistent with the new model.

![Matched baseline fitting curves and test errors](../../figures/pbs_half_baseline_fit_20261114.png)

### Artifacts and final state

Each arm retains compact `*_selected.pt` and `*_final.pt` networks on GPU B,
with offset/alpha/model configuration, plus per-row test errors. Reconstruct
using `HalfCallValue` and its named parameter state; the existing production
`make_model` registry is intentionally unchanged.

Paired analysis: `scripts/analyze_pbs_half_baseline_fit.py`;
figure: `scripts/plot_pbs_half_baseline_fit.py`.
The1.1MiB `results_compact.tar.gz` was downloaded and verified on the laptop:
SHA256`03e536c9cffecdc68e06ade2bec382eddcb87eee3c60cbab6218d0982fa8329e`.
Models and datasets stay on GPU B. GPU B is idle with B12 PAUSE retained;
GPU A remains stopped with its disk retained. No deletion, new games,
whole-game evaluation, or indefinite training was launched.

## Follow-up: what does the deterministic baseline miss?

At the user's request, audited the saved953 PBSs and inspected concrete
high-error hands. This took0.60seconds of timed GPU calculations, excluding
startup/loading. It does not start another fitting or learning run.
Script:`scripts/probe_pbs_deterministic_reply.py`;
small local/remote result:`reply_audit.json` in the same artifact directory.

### The baseline already uses the PBS

P1 selects its best action against forced CALL separately for every own hand,
using the opponent range conditional on that hand and blockers. P2's head
then integrates over P1's range conditional on each P2 hand. The half mixture
therefore depends on **both range factors**, not just the latest claim.
It ignores richer opponent responses and continuation incentives.

The value for a particular P2 hand can already reflect that P1 acted without
knowing that hand. P1's policy is selected using its public belief; evaluating
the policy for P2 hand `y` does not reveal `y` to P1. An externally misspecified
public range is a separate issue: the model is given one reference PBS, not
an arbitrary pair of inconsistent private belief models and a third true deal
distribution. That issue cannot be fixed simply by adding rank-summary inputs.

### Error is strongly dependent on the available continuation

Fixed-alpha0.5 baseline, same127 final-test positions, production hand weights:

| Latest claim category | Test PBSs | P1 RMSE | P2 RMSE |
|---|---:|---:|---:|
| Pair | 4 | 0.24865 | 0.26115 |
| Two pair | 7 | 0.17011 | 0.25799 |
| Trips | 14 | 0.14124 | 0.26149 |
| Full house | 78 | 0.08396 | 0.17424 |
| Quads | 24 | **0.02725** | **0.01770** |

All of these positions are at **public ply4**. These strata do not measure
whole-game visitation rates. Small pair/two-pair samples preclude precise
category-wide claims. Quads positions have complete-terminal teacher labels;
the more open positions often still have neural-backed approximate labels.

### A cheap extra reply is not automatically a better baseline

Kept P1's half-mixture action rule fixed, updated its range after every raise,
and let P2 choose its best CALL/raise against P1 then being forced to CALL.
This is an exact evaluation of a specified shallow policy profile, not an
equilibrium solve. The original P1 action rule is not reoptimized against the
new P2 responses. Off-path responses to zero-reach actions use P1's parent range.

| Raw baseline | P1 RMSE | P2 RMSE | Combined |
|---|---:|---:|---:|
| Original half mixture | **0.10105** | **0.17905** | **0.14538** |
| P2 takes its best extra reply | 0.20946 | 0.23743 | 0.22388 |
| P2 mixes forced CALL / best reply50:50 | 0.11216 | 0.18223 | 0.15131 |

No coefficient was fitted. P2's conditional value improves against the fixed
P1 policy, as verified numerically, but closeness to the teacher worsens overall.
This is evidence against blindly replacing the offset with an extra unilateral
best-response calculation. It does not refute a shallow game where both players
optimize, or using the reply values as extra network inputs.

Concrete examples, values in[-1,+1], conditional on the listed P2 hand:

| Public history | P2 hand / posterior | Half | Extra reply | Teacher |
|---|---|---:|---:|---:|
| Pair3, pair6, trips3, trips5 | 23556 /8.32% | -0.4746 | +0.1259 | -0.0261 |
| High4, trips6, full house1-over6, full house6-over1 | 45666 /7.65% | +0.3496 | +0.5301 | -0.3472 |
| Pair3, trips2, trips3, full house3-over2 | 11456 /2.21% | -0.5257 | -0.5257 | +0.5616 |

These illustrate different failure modes. Missing P2 responses explain some
errors; in other cases the fixed P1 CALL/raise mixture is itself too exploitable,
or the teacher's strategic continuation differs much more substantially. The
second example is in the complete-terminal teacher region. The third has an
approximate teacher and should not be treated as a known exact value.

Correctness: independent scalar traversal on a small game, zero-sum consistency,
value bounds, and per-hand P2 improvement against fixed P1 all pass. The two-seat
mixture model and production inference remain unchanged. No new games, long
searches, additional fit, or automatic learner resume.

### Implications for the next discussion

- The fixed-half offset remains the successful matched-fit candidate.
- Baseline-only leaves are a useful separate test. More local CFR iterations
  reduce solve error, but do not remove a fixed continuation approximation;
  repeated cold solves alone do not create an accumulating learning process.
- Deterministic features worth screening include the best-versus-second-best
  action gap, available-raise value profiles, and the opponent's reply gain
  after correct Bayesian range updates. These describe decisions more directly
  than generic marginal moments.
- A small terminal/restricted game should let both players adjust if it is
  intended as an equilibrium-like value approximation. An asymmetric reply
  profile can still be useful as a feature or an attacker.
- Absence of a neural network does not by itself guarantee lower inference
  cost: all-hand/action enumeration must be compared with batched network
  inference in the real search. The clear saving is no target-collection/fitting
  loop for a fixed baseline-only agent.
