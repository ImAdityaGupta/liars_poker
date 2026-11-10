# 30-claim PBS value recipe screen

## Question

Can better value fitting, valid value bounds, full-support beliefs, or training on
the beliefs queried by search improve the overnight round-61 agent?

The expensive corrected D1 evaluations were stopped at the user's request.
Completed evaluation records and caches are retained. This screen uses the
historical best 30-claim policy as a cheap opponent, in both seats. These scores
measure head-to-head strength, **not exploitability**.

## Fixed starting point

- Research VM58333403, RTX5090; separate 5v5 machine unaffected.
- Source: `artifacts/pbs30_20261104/main/checkpoint.pt`, verified tensor-for-tensor
  against published round0061. Four replay batches contain 75,865 PBS rows.
- Depth-two blocks; 512 alternating CFR+ updates; linear private-iterate
  sampling; keep each sampled block until its boundary. No policy network.
- Deterministic Torch reductions, TF32 `high`, canonical search batch64,
  value inference chunks65,536. Baseline uses the same numerical protocol.
- Persistent Adam, saved optimizer step116,500. Saved learning rate is
  **4.7573593e-5**; the ordinary fit schedule starts at1.5e-4.

## Finite queue

| Family | Changes | Saved/evaluated candidates |
|---|---|---|
| Baseline | None | Original round61 |
| More fitting | Same frozen replay and Adam; constant saved learning rate | Actual extra4k,8k,16k update snapshots |
| Bounds | Contract both centered value heads together into[-1,1] | Frozen change, then refreshed rounds1 and4 |
| Support | Uniform action tremble epsilon1e-4 throughout search and play | Frozen change, then refreshed rounds1 and4 |
| Support sensitivity | Epsilon1e-3 | Frozen change only |
| Query coverage | Add independently solved targets at internal search-boundary beliefs | Refreshed rounds1 and4 |

Every family starts independently from round61. The bounded/support/query
branches each run four fresh rounds, replacing the original four-round replay.
Each round retains the original2,000 fitting steps, batch1,024, persistentAdam,
and cosine fitting schedule. Bounds/support collect16,384 trajectory episodes.
The query branch collects8,192 episodes and adds approximately as many query
targets as non-opening trajectory rows. This is a budget-conscious comparison,
not an exact equal-compute comparison; actual times are logged.

Screen each candidate on2,048 independent public trajectories per seat.
Select the best candidate within each family using combined seat win rates;
confirm the best two challenger families plus the baseline on8,192 trajectories
per seat with new random streams. Save selection before confirmation and do not
pool screening samples into confirmation CIs. Every trajectory integrates the
private-hand distribution exactly; trajectories, not individual hand pairs,
are the statistical sampling units. Jobs have40-minute emergency caps, split
between seats; completed counts and any shortfall remain visible.

## What the modifications actually do

**Bounds:** center the two heads using the existing weighted zero-sum operation,
then divide both by their shared maximum absolute defined value (or1 if already
bounded). This preserves weighted zero sum and the payoff bounds. It is a radial
contraction, not a closest-point projection; one large error can shrink other
values too. CALL remains exact. Compatible hands with zero own reach remain
defined and trained; only genuinely undefined conditional values are zeroed.

**Support:** the executed strategy is `(1-epsilon)*p + epsilon*uniform`.
Regrets use the corresponding intended-action values, including the uniform
component. Beliefs follow that executed policy. Strategy averaging does not
apply the tremble a second time. This is a perturbed game, not merely a numerical
patch; its actual playing strength must be measured.

**Query coverage:** sample candidate boundary beliefs from sampled CFR iterates,
independently of which action the trajectory actually chooses. A separate RNG
keeps instrumentation from changing the played trajectories. Reservoir sampling
limits storage. Label these beliefs with new local512-update solves; copying
the critic's current output would provide no new learning signal. Give query
and trajectory data equal non-opening fit mass; preserve the original5%
opening mass. The query targets still bootstrap from the critic beyond their
local tree: these are not terminal-oracle labels.

## Measurements and interpretation

- Historical opponent win rates for both seats with95% CIs.
- Combined historical deficit `100% - P1 win% - P2 win%`, clearly distinguished
  from exploitability. Selection can specialize to this one opponent.
- Held-out bootstrap-target RMSE, by stage and compatible zero-own-reach hands.
  This measures consistency with labels, not their game-theoretic accuracy.
- Out-of-bounds predictions; opening policy total variation versus baseline.
- Collection/fitting/evaluation wall time and actual sample counts.
- Query-label held-out error before and after fitting.

Frozen bounds/support separate immediate deployment effects from retraining.
Extra fitting tests underfitting without generating new data. Four-round branches
test whether the learning loop can benefit, rather than judging a changed model
solely on its first use. Independent final confirmation limits selection noise.

## Operations

Runner: `scripts/run_pbs30_recipe_screen.py`; launch gate:
`scripts/start_pbs30_recipe_screen.sh`. Output:
`artifacts/pbs30_20261104/recipe_screen/`.

Session `pbs30_recipe_screen`; log `run.log`; resumable per-family checkpoints,
candidate models, opening distributions, targets, audit scores, and JSON events.
Place `PAUSE` in this directory to stop at the next phase boundary.
Dashboard: [localhost18808](http://localhost:18808), reused for this screen.
The queue ends after independent confirmation; no automatic D1 or further training.

## Status

**Completed5 November01:24 UTC**, wall time3h49m. All planned candidates and
independent confirmations completed. Research GPU idle;69-claim run not queued.
Local dashboard tunnel restored on the subsequent status check.
Machine-readable results: [saved summary](../../data/pbs30_recipe_screen_results_20261105.json).

### Independent confirmation

8,192 public trajectories per seat, new random streams; these scores are not
pooled with the screening samples used to select finalists.

| Candidate | P1 win%,95% CI | P2 win%,95% CI | Historical deficit%,95% CI |
|---|---:|---:|---:|
| Original round61 |49.822 [49.410,50.234]|48.963 [48.511,49.414]|1.215 [0.604,1.827]|
| Extra16k fitting |49.726 [49.317,50.134]|48.552 [48.106,48.997]|1.723 [1.118,2.327]|
| Frozen support1e-4 |49.696 [49.259,50.134]|49.157 [48.719,49.595]|1.147 [0.527,1.766]|

The apparent extra-fitting improvement did **not** replicate. Its confirmation
point estimate is worse, but the difference from baseline is not statistically
clear. Tiny support is effectively tied on combined historical performance.
No tested modification establishes a stronger policy. Extra fitting barely
changed held-out bootstrap RMSE either; this does not support simple underfitting
of the saved replay as the main explanation.

### Remaining screening results

2,048 trajectories per seat; no independent confirmation for these candidates.

| Candidate | P1 win%,95% CI | P2 win%,95% CI |
|---|---:|---:|
| Bounds after4 rounds |50.355 [49.501,51.210]|48.236 [47.301,49.171]|
| Support after4 rounds |49.916 [49.048,50.785]|49.269 [48.413,50.126]|
| Query coverage after1 round |50.134 [49.297,50.971]|47.883 [46.982,48.783]|
| Query coverage after4 rounds |49.991 [49.172,50.811]|47.951 [47.045,48.857]|

Query coverage did not improve the screen and its P2 point estimates worsened.
This tests one particular allocation of collection/labeling compute and four
refresh rounds, not the general value of query-aware training. Bounded training
also showed no consistent gain. All comparisons remain fixed-opponent results,
not exploitability measurements. A69-claim run should not assume any of these
changes has been validated as an improvement.

### Launch verification

Launched4 November21:35 UTC. All34 tests pass locally and on the VM. The GPU gate
reproduced the original sampled policy and target values bitwise; independent
query labeling, data collection and fitting passed. On64 real saved roots,
128 updates took0.514s unchanged,0.525s bounded and0.525s with support. This is
a small timing check, not a prediction for the full queue. Monitor HTTP and
live status verified through localhost18808.

Old corrected D1 evaluation remains paused, and its saved records are retained.
