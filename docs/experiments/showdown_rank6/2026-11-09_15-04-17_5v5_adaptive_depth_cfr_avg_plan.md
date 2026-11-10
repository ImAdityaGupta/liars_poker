# 5v5 PBS: shared four-ply opening, deeper later blocks and modified CFR-AVG

**Status: proposed, 9 November 2026. No implementation, benchmarks or new training
launched by this write-up.** The cold-feature experiment continues unchanged.
This is the detailed successor to the [earlier scaling discussion](2026-11-07_02-26-57_pbs_next_experiments_and_compute_scaling.md#9-november-update-uniform-opening-depth-and-modified-cfr-avg).
In particular, it replaces the suggestion to keep every later block at depth two.

## Goal and hypotheses

Train a stronger general 5v5 policy, using the frozen hybrid at update 74,000
only as an evaluation opponent. Improve both seats rather than training a best
response to that opponent. Head-to-head scores measure this first objective;
they do not establish lower exploitability.

The proposed changes address three distinct limitations:

1. **Short local horizons:** jointly optimize the first four public actions and
   use deeper blocks later when their smaller remaining action spaces permit it.
2. **Difficult value inputs:** modified CFR-AVG uses beliefs induced by the
   average strategy, which may be easier to learn than oscillating individual
   iterate beliefs. Its value correction and belief handoff must change too.
3. **Missing supervision where search queries the network:** collect fresh
   teacher labels at actual frontier/query beliefs, across both alternating
   player updates, and continue fitting throughout the experiment.

This is an empirical adaptation of ReBeL's practical modified CFR-AVG. The
paper explicitly leaves its general depth-limited guarantee open; passing
our checks establishes implementation consistency, not a safety theorem.
[ReBeL, Appendix I](https://arxiv.org/html/2007.13544v2#A9).

## Current evidence and why we are waiting

At 15:04 UTC the current cold-feature run had saved eight rounds and was
collecting round nine, with GPU utilization 100%. It had generated 93,481 new
labels, including 50,904 additional query labels, with a 200,000-row replay.
Training used 170.6 minutes and evaluation 24.2 minutes.

The latest completed evaluation is **round six**, not round eight:

| Cold checkpoint | Trajectories / seat | P1 wins | P2 wins | Balanced wins, 95% CI |
|---|---:|---:|---:|---:|
| Before fresh learning | 256 | 47.221% | 45.567% | 46.394% [45.463, 47.325] |
| Round 1 | 128 | 47.987% | 45.460% | 46.723% [45.472, 47.975] |
| Round 3 | 128 | 49.605% | 46.203% | 47.904% [46.615, 49.193] |
| Round 6 | 256 | 50.584% | 46.516% | 48.550% [47.670, 49.429] |

This is meaningful recovery from the frozen cold candidate, particularly for
P1. It has not established an improvement over the previous fresh-data policy
(48.909% balanced) or the warm continuation (49.056%). P2 remains the weaker
seat. Preserve the existing six-hour run and its final independent evaluation
before choosing the starting checkpoint for the next experiment.

All eight fitting rounds accepted an update, but the fixed 256-position error
improved from 0.17045 before learning to 0.15701 at round two, then rose to
0.16366 at round eight. Moving-label validation improved within each fit.
Neither error measure is equilibrium ground truth. The hypothesis that fresh
learning can rescue the cold candidate is gaining support; the hypothesis that
better historical-label RMSE necessarily means better play is not.

See the [current run report](2026-11-09_11-19-04_5v5_cold_feature_continuation.md)
and [saved review evidence](../../data/pbs55_cold_review_20261109_1504.json).

## Proposed policy and learning loop

```mermaid
flowchart TD
    A[Freeze one trained value network] --> B[Fresh shared four-ply opening solve]
    B --> C[Stream selected iterates into many trajectories]
    C --> D[At each block boundary choose affordable depth]
    D --> E[Fresh local CFR-AVG solve]
    E --> F[Play selected block; propagate average-strategy beliefs]
    F --> D
    B --> G[Collect root targets and sample frontier queries]
    E --> G
    G --> H[Batch additional teacher solves and refresh old labels]
    H --> I[Fit network with persistent Adam and replay]
    I --> A
```

### Depth selection

An action is one public move by either player. A four-ply opening includes
P1's opening, P2's reply, P1's next decision and P2's next decision, unless a
CALL terminates earlier. Every legal action remains available.

- Use depth four at the initial PBS. Its unique starting beliefs allow one
  solve to serve all preassigned collection trajectories for this network.
- At subsequent block boundaries choose among depths 2, 4, 6, 8 and terminal
  expansion using measured cost and peak memory. Depth two is a fallback for
  expensive early positions, not a blanket restriction on later play.
- Use uniform depth within a block, truncated naturally by terminal CALLs.
  No selective branches, policy-based action pruning or uneven trees in this
  first experiment.
- Choose depth before solving, from public tree structure and a frozen cost
  schedule. It must not depend on the actual private hand, the sampled iterate,
  or which opponent is being evaluated. Numerical batching should not silently
  change the declared policy's depth or update budget.
- As the remaining action space shrinks, permit greater depth and eventually
  terminal expansion. Terminal expansion removes neural approximation at that
  frontier, but finite CFR iterations still leave solving error.

For intuition, if there are `m` legal raises including the maximum claim, the
nonterminal frontier at depth `d` has `choose(m-1, d)` public histories. The
maximum claim leads to a forced exact CALL and needs no neural continuation.

| Remaining raises m | Depth 4 neural frontier | Depth 6 neural frontier |
|---:|---:|---:|
| 69 | 814,385 | Too large for the initial plan |
| 30 | 23,751 | 475,020 |
| 20 | 3,876 | 27,132 |
| 15 | 1,001 | 3,003 |
| 10 | 126 | 84 |

These are leaf counts, not runtime estimates: interior nodes, exact CALL work,
both hands, average accumulators and batches also cost time and memory.
Use complete tree counts and measured timings to set the eventual schedule.
The previous depth-four opening took 17.2 minutes for 512 updates with an older
network/engine; it is not a current estimate.

### Three different update clocks

| Event | What persists? | What resets? |
|---|---|---|
| CFR update within one local solve | Network weights, regrets and averages | Current reaches/values are recomputed as required |
| Neural prediction refresh within that solve | Same network and accumulated solver state | Cached predictions at obsolete beliefs |
| A newly trained network / a new PBS solve | Trained network, replay and Adam across rounds | Local regrets, averages, iteration count and prediction caches |

No cumulative-regret warm start across fitted network versions in the initial
experiment. Cache keys include model version, specification, public state,
root beliefs, solver convention, depth, update count and refresh schedule.
Identical public history alone is insufficient to reuse a later solve.

## Phase A: arithmetic and policy-contract validation

Use small late subgames of the actual 5v5 game, including all 246 possible
private rank-count hands. This checks the mathematics without another training
campaign on a different game. No GPU checks start until separately authorized.

### A1. Averaging and value correction

For linear weights `w_t=t`, maintain own-reach-weighted average strategies,
not a simple mean of action probabilities. Let `W_t=sum(w_1,...,w_t)`.
The planned effective counterfactual leaf value is

```text
q_effective_t = (W_t*q_average_t - W_(t-1)*q_average_(t-1)) / w_t
```

Here `q_average_t` includes the compatible opponent reach mass appropriate
to the average policy. Establish this quantity from the actual solver's payoff
and reach conventions; do not apply the difference to normalized conditional
predictions and then blindly multiply by a different current mass.

Required checks:

- With a fixed payoff matrix / frozen history-level continuation, recover the
  direct current-reach counterfactual values by the weighted difference.
- Check the telescoping weighted sum, initialization at t=1, payoff signs,
  blockers and both player orientations.
- Specify alternating half-step indexing explicitly. Keep separate required
  caches for the two updates; do not difference predictions from incompatible
  profiles. Test against a slow reference before graph capture.
- At a fully terminal frontier, match ordinary CFR+ under the same update and
  averaging schedule. Test complete small traces, not only one backup.
- Check sparse support, zero reach, tiny compatible masses, and rescaling of
  unnormalized root factors. Impossible deals must retain zero probability.
- Compare double-precision references with float32 at long update counts.
  Record cancellation error and outliers in the value difference. Effective
  CFVs can exceed conditional payoff bounds; do not silently clamp them.

The practical correction with a changing learned continuation remains an
approximation even if every fixed-continuation identity passes.

### A2. Sampling, block handoff and streaming

- Keep the declared linear sampling law over all actual CFR iterations.
  Refresh intervals must not quantize or otherwise bias the sampled iteration.
- The selected **current iterate** supplies actions for the complete block.
  Its corresponding **average strategy** supplies modeled beliefs for the
  next PBS under the CFR-AVG convention.
- On a manageable tree, retain selected current and average profiles and
  compare every action probability, terminal reward and boundary belief with
  the streamed implementation using identical draws.
- Exercise both seats, early CALLs, multiple trajectories selecting the same
  iterate, and trajectories selecting different iterates.
- Keep the evaluator's actual joint distribution separate from the solver's
  modeled PBS. Against a fixed opponent, weight outcomes using that opponent's
  actual actions; do not replace its range with our assumed average strategy.
- Hidden search draws stay hidden from opponents. Reuse only solves with
  identical inputs, and use independent deployment draws as specified.
- Verify that changing batching/padding does not change the intended mixture
  or handoff law. Report float-rounding effects separately from algorithm bugs.

### A3. Labels and the training distribution

- Root value targets, frontier query inputs, selected-iterate paths and child
  belief construction must use one documented CFR-AVG convention.
- Sample neural queries across the solve and both alternating phases. Include
  exploratory branches, not only the final iterate or realized public path.
- Give sampled frontier PBSs fresh local teacher solves. Use the affordable
  depth schedule there too; a two-ply teacher is a minimum-cost fallback.
- Internal two-ply states of a four-ply opening may also receive fresh labels.
  Do not treat the parent's backed-up internal value as an equilibrium label
  automatically: our earlier audit found that shortcut unreliable.
- Reusing the opening across thousands of games must not duplicate its root
  label thousands of times in replay. Distinct query beliefs can still supply
  many useful training examples.
- Keep validation splits fixed by PBS identity, refresh old labels explicitly,
  and record target age/source/depth/model version. Keep a fixed diagnostic
  set as well as validation on freshly generated targets.

**Exit gate:** deterministic reference checks pass, GPU/eager/graph paths agree
within documented numerical tolerances, and one complete collect-fit-save-resume
smoke works. No long run while a handoff or averaging discrepancy is unresolved.

## Phase B: measure depth and refresh efficiency

Use one frozen checkpoint selected after the cold run finishes. Save its hash.
First measure a short opening trace (for example 32-64 timed updates after
warm-up), then project and, if affordable, verify a 512-update solve. Extend
to 1,024/2,048 only after the initial cost/memory check.

Measure representative real early/middle/late PBS batches, both actors, and
sparse ranges. Sweep numerical batches upward until throughput stops improving
or memory limits intervene, accounting for real batch occupancy. Time:

1. Tree/workspace construction and graph capture, separately from reuse.
2. Belief construction, neural features and network inference.
3. Exact CALL values, backups, average accumulation and regret updates.
4. Sampled-iterate streaming and boundary-state storage.
5. End-to-end collection, query labels, fitting and checkpoint overhead.

Include all CFR-AVG buffers in peak VRAM. Do not retain every full opening
iterate: stream all preassigned trajectories/pools in one solve. Extra evaluation
pools requested later may require another solve; sharing is not unlimited.

### Refresh intervals

Begin with **refresh 1** for the correctness reference. Then test 4 and 8 on
the same model/PBSs; try 16 only if 8 offers a material further saving and is
stable. Current production uses refresh 4 and remains unchanged.

The old two-ply comparison took 31.62 / 22.28 / 20.35 minutes for refresh
1 / 4 / 8. Refresh 8 saved little beyond 4 and harmed P2 in that test. A deeper
tree and a different feature model may change this tradeoff; do not extrapolate
either the old speed ratio or the old strength result as a new measurement.

For modified CFR-AVG, explicitly measure jumps when cached predictions refresh.
Average beliefs may move slowly, but the weighted value difference can amplify
prediction changes. Compare raw-value error, reach-weighted CFV error, selected
policy differences and whole-game scores. Refreshing stale predictions must not
reset regrets. Exact terminal values remain fresh at every update.

**Deliverable before a long run:** a depth/update/refresh/batch schedule with
measured collection throughput, memory use, opening amortization and a realistic
evaluation budget. If refreshing every update is the only stable variant,
report its cost explicitly rather than silently accepting an unstable cache.

## Phase C: bounded policy and target-quality diagnostics

Reuse completed depth-two CFR-D results as historical context. On one frozen
network, use small paired comparisons to separate:

| Comparison | Question |
|---|---|
| Depth two CFR-D vs depth two modified CFR-AVG | Does the new leaf/handoff convention behave sensibly? |
| Depth two vs shared four-ply opening under CFR-AVG | Does opening depth help before retraining? |
| Four-ply opening with shallow vs adaptive later blocks | Do deeper affordable later solves help? |

Do not create three long training controls. These are short diagnostics, sharing
opening work and random streams wherever mathematically valid. Start with 128
public trajectories per seat for a functioning-policy screen. Expand promising
comparisons to 256/512 only when their uncertainty matters for the next decision.
An uncertain frozen-model result does not by itself reject a method whose new
query distribution requires learning. An obvious mechanical failure does.

For selected actual query states, compare network predictions with longer/deeper
teacher solves. On small terminal-expandable subgames, compute an exact best
response to the local averaged policy to measure its local gap. This is a local
diagnostic, not whole-game exploitability and not an exact solution merely
because the tree has been expanded to terminals.

Compare prediction error under beliefs, action-value errors and decisions
selected by search. Also record average-belief drift versus current-iterate
drift to test the actual motivation for CFR-AVG. Keep per-seat and depth buckets.

Budget the first GPU diagnostic stage as roughly 10-20 minutes of timing/checks
and a separately estimated match allowance; these are spending limits, not
predicted completion times. Short traces come before expensive full searches.
Stop extra parameter sweeps once a stable, affordable candidate is established.

## Phase D: proposed longer learning experiment

After review and authorization, run one separate branch for an initial **12
active hours including evaluations**, saving at each completed round. This is
a proposed review window, not a new deadline or launch for the current job.

| Setting | Starting plan |
|---|---|
| Initial network | Review cold final versus warm/fresh references; avoid selecting an isolated noisy peak |
| Initialization | Selected model, its matching Adam and replay; record target provenance and refresh old-method labels |
| Opening | Shared full four-ply search, fresh solver for each frozen model |
| Later search | Measured uniform-depth-per-block schedule: 2/4/6/8/terminal |
| Solver | Alternating CFR+ with validated modified CFR-AVG and linear iterate sampling |
| Updates | Benchmark 512/1,024/2,048 opening; initially 1,024 ordinary and 4,096 evaluation where affordable; record any depth-specific choices |
| Neural refresh | Select from validated 1/4/8 candidates; not assumed to remain 1 |
| Collection | Begin with 2,048-4,096 trajectories/round, adapting to measured round time and batch occupancy |
| Replay | 200k rows initially, source-aware and age-aware; no repeated opening-label inflation |
| Extra query labels | Start near 35% of collection time, covering actual frontier beliefs and both phases |
| Older label refresh | Start near 10% of collection time, including held-out labels without changing their split |
| Fitting | Persistent Adam, LR 1e-4, batch 1,024, belief-weighted Huber with 10% hand-coverage floor; up to 16k updates with held-out selection |
| Evaluation opponent | Frozen hybrid74k, both seats; never a training opponent |

Old CFR-D replay labels are not automatically ground truth for the new finite
solver. Track their source, retain useful broad coverage, and replace stale
labels. Keep fixed historical-label diagnostics separate from the moving-label
training validation used for selecting fits.

If deeper collection severely reduces fresh labels/hour, trade search updates
and collection mix before simply extending runtime. Keep a meaningful stream
of fresh diverse PBSs; one excellent opening solve cannot train the whole game.
Do not infer learning progress merely from more accepted fitting updates.

### Evaluation and decision rules

- Run a small initial policy check, then aim for 256 trajectories/seat roughly
  every two training hours, subject to the measured 10-20% evaluation-time budget.
  Use private-hand integration and independently calibrated control variates.
- Share the opening across all preassigned pools for a frozen configuration.
  Log search construction separately from marginal extra trajectory cost.
- Final evaluation: initially 512/seat on independent streams; extend to
  1,024 if measured cost permits or the comparison is close enough to matter.
- Keep deployment search settings fixed across the learning curve. If settings
  change, start a separate curve and explicitly compare the frozen network at
  old/new settings. Do not confuse better evaluation search with better learning.
- Report P1, P2 and balanced win rates, nominal 95% trajectory CIs, sample counts,
  paired changes where raw matched samples exist, and training/evaluation time.
  Do not pool games from different checkpoints into a single policy estimate.
- Track first-claim categories, CALL rate, block depth distribution, terminal
  frontier fraction, and network query counts to interpret behavioral changes.
- A balanced score above 50% with independent confirmation would establish a
  head-to-head win against this hybrid. A lower whole-game exploitability claim
  requires an additional attacker evaluation; it does not follow from that score.

If play improves and fresh-target fitting remains healthy, continue reviewing
learning versus time. If it stalls, use the measured query errors, local gaps,
belief drift and label age to decide whether the next bottleneck is search,
coverage or fitting. Do not launch another broad recipe screen by default.

## Artifacts and operational requirements

When implemented, record configuration/model hashes, full update/depth/refresh
conventions, timing breakdowns, replay provenance, validation traces, per-pool
evaluations and sampled iteration seeds. Keep one rolling resumable checkpoint
and compact per-round model/results; avoid full per-iterate opening archives.

Dashboard requirements: both seats with numerical CIs, balanced score, completed
versus in-progress rounds, cumulative targets and wall time, depth/refresh mix,
evaluation fraction, and accepted fitting steps. Log axes and zoom must remain
usable. Pause/resume must preserve Adam, replay, counters and random state.

The current cold experiment and its dashboard are unchanged. This document
authorizes no remote work by itself; benchmarks and the longer run remain pending.
