# Last-claim game: an exact continuation without teacher labels

**Status, 23 November 05:15 UTC: bounded GPU experiments complete; the original
precision evaluations resumed automatically. Results are below; the original
proposal remains for context.**
Written for Codex to implement and run. It must not disturb the running
coherent-continuation learner or its scoring queue (dashboard 18813). Stage A is
small enough to run on the laptop (one job, under `nice`) or on a free GPU slot.

## Why

In the current SoG-style learner, almost all time goes into searches:

- In the 21 November cycle-3 recipe, teacher labels took 20.5 of 49 minutes and
  own-D1 scoring 21.5 minutes; fitting took 20 seconds.
- The teacher labels exist only to fit the continuation table
  `M[c][x_actor][x_other]`.
- That table stands in for "what happens if play continues past this leaf".

This plan tests whether a deterministic object can replace that learned table:
the exact solution of a modified game in which players see only the last claim.

## The modified game

Same deal, hands, claims and payoffs as 5v5 (six ranks, 69 claims, 246
rank-count hands per player). The only change: **at every decision a player
observes only its own hand, the last claim and which seat it is**, never the
earlier claims.

- **Public nodes:** `(c, m)` for last claim `c ∈ {root, 0…68}` and mover
  `m ∈ {P1, P2}`. There are 139 of them, including the root `(root, P1)`.
- **Actions at `(c, m)`:** CALL (illegal at the root), or raise to any `c′ > c`.
  A raise leads to `(c′, 1−m)`.
- **Public edges:** about 4,700. Claims strictly increase, so no path revisits a
  node: the game has imperfect recall but no absentmindedness.
- **Policy:** `π_m(a | c, x)` per seat, about 34k information sets. Also try a
  seat-symmetric variant with one policy shared by both seats.

The modified game's policies are legal in the real game: they simply ignore
the history.

## Solver: CFR+ on the public graph, with hand-pair reach

Paths merge at graph nodes, so joint reach no longer factorises into two range
vectors. Track a 246 × 246 matrix per node instead: about 8.4M numbers in total.

Notation:
- `d[x1,x2]` is the deal weight, including blockers (0 for impossible pairs).
- `U[c][x1,x2] = 1 − 2·truth[x1,x2,c]` is the caller's utility. P1's utility
  from a CALL by mover `m` is `s_m·U`, with `s_P1 = +1` and `s_P2 = −1`.

```
for t = 1 … T, alternating the updating seat p:

    # forward: joint reach before acting at each node
    J[root] ← d
    for nodes in increasing c:
        for each raise c → c′ by mover m:
            J[(c′, 1−m)] += J[(c, m)] ⊙ π_m(c′ | c, x_m)    # scales the mover's hand axis

    # backward: P1 value per hand pair, no chance weights
    for nodes in decreasing c:
        W[(c, m)] ← π_m(CALL | c, x_m) · s_m·U[c]  +  Σ over c′ > c of π_m(c′ | c, x_m) · W[(c′, 1−m)]

    # regrets for seat p at its nodes
    Q_a(x)   ← Σ over the other's hand of  J[n][x, ·] · s_p · (child value or CALL payoff)
    V(x)     ← Σ_a π_p(a | c, x) · Q_a(x)
    R_p(c, x, a) ← max(0, R_p(c, x, a) + Q_a(x) − V(x))       # CFR+
    π_p ← regret matching on R_p

    # average, linear in t
    A_p(c, x, a) += t · ρ(c, x) · π_p(a | c, x)
        where ρ(c, x) = Σ over the other's hand of J[n][x, ·]
```

At the root, P1's mass is `d`. Hand axes follow the real seat, so the
transposes are handled explicitly.

**Design decisions, with defaults. Each needs a quick comparison.**

1. **Regret weighting.** The default uses full joint reach (own, opponent and
   chance) at the node. Each path meets an information set at most once, so this
   is the exact gradient of expected utility for that behavioural probability.
   On perfect-recall parts it equals standard counterfactual regret up to a
   positive per-information-set scale.

   Information sets the player itself never reaches get no updates. Variant: mix
   1e-3 uniform into the policy used for the forward pass only.

   Do **not** compute counterfactual reach by setting own probabilities to 1 on
   the graph: summing over all own paths grows exponentially and has no clear
   meaning.
2. **Averaging.** Under imperfect recall the behavioural average is not exactly
   the mixture of iterates. Save both the linear average (weights above) and the
   final current iterate, and evaluate both.
3. **Precision.** Use float64 for `J` and the accumulated regrets and averages
   in the first implementation. Measure float32 against it afterwards.
4. **Alternating updates and regret matching+** as above. Simultaneous updates
   are a later variant only.

**Expected cost (estimate, to be measured):**
- Each pass touches about 4,700 edges × 60,516 hand pairs.
- Each iteration does a few forward and backward passes: on the order of 10⁹
  multiply-adds. That should be milliseconds on a GPU, or a fraction of a second
  on the laptop CPU.

Budget runs in **measured minutes** (stage A: 30 minutes), checkpoint every 2
minutes, and compare snapshots by iteration afterwards.

**No convergence guarantee.** CFR on imperfect-recall games may oscillate, and
a behavioural equilibrium need not exist. Report:
- total positive regret over time;
- average-policy change between snapshots;
- the own-D1 gap in the real game, which is what matters.

If the averages do not settle, say so rather than tuning until they look settled.

## Correctness checks (before any scoring)

1. **Fixed-policy values.** For random and saved fixed policies, the graph's
   backward `W` (times `d`) must match `evaluate_fixed_policy` in
   `scripts/pbs_representation_baseline.py` (seat-symmetric policies) to about
   1e-6 in float64.
2. **Probability conservation.** Total CALL-terminal reach equals total deal
   mass, and P1 expected value from `J` agrees with the value from `W`.
3. **Graph versus tree on a small game.** On a truncated variant (for example,
   the last 12 claims from a fixed start), expand the graph into the full
   history tree, tying information sets by `(c, m, x)`. For random policies,
   check that reach, values and per-information-set regret increments match the
   graph exactly.
4. **Zero-sum and bounds.** `|W| ≤ 1`, and seat values are consistent.
5. **GPU versus CPU** agreement on a few iterations.

## Stage A: solve the last-claim game and score it in the real game

1. Solve for a 30 measured minutes budget. Snapshots every 2 minutes. Run both
   regret-weighting variants, and seat-specific versus seat-symmetric policies.
   These runs are short, so run them one at a time.
2. Wrap the policy as an agent with
   `tensor_probabilities(histories, actor)` that looks up `(last claim, seat,
   hand)`. That's a trivial adapter, and no search is involved.
3. Score own-D1 in the **real** game with the SoG lab scorer
   (`scripts/pbs_sog_evaluation.py`, normalized D1, compatible hands
   integrated). A table policy needs no search, so use at least 4,096
   trajectories per seat. If a thin adapter to `TensorD1Evaluator` is
   straightforward, also score 1,048,576 games per seat, which is comparable to
   H152's 4.93%.
4. Play it head to head against H152 in both seats.
5. Also score the 10 November last-claim baseline policy
   (`build_backward_baseline` in `scripts/pbs_continuation_baseline.py`) in the
   same way, as a reference point.

**What it tells us:** how much history matters. A table that ignores history
cannot react to how the claims got here, and D1 may exploit that heavily. Any
result is informative.

## Stage B: the exact table as the SoG leaf, with no learning

The solved graph values **are** a continuation table for the solved policy.

- **Default, `M_full`:** the actor-relative value of node `(c, actor)`.
  - For P1 actors: `M[c][x1][x2] = W[(c, P1)][x1, x2]`.
  - For P2 actors: `M[c][x2][x1] = −W[(c, P2)][x1, x2]`.
  - CONTINUE then means "defer to the solved policy", including its own chance
    of calling.
- **Variant, `M_raise`:** the value conditional on not calling. Fall back to
  `M_full` where the raise probability is below 1e-6.
- **Conversion to `ChoiceMatrixValue`** (`scripts/pbs_sog_matrix_value.py`):
  `correction = M − call_utility`, with 0 where `d = 0`. Values are per hand
  pair, without chance weights.
- **Seat-specific policies** give different P1-actor and P2-actor tables. That
  needs a small change so the leaf picks the table by `tree.actor`. The
  seat-symmetric variant needs no change.

**Evaluation (paired seeds, same opening and search settings as the
opening-scale study's 4k controls):**

| Arm | Leaf table |
|---|---|
| Reference | Current coherent-continuation learner, latest checkpoint (record which) |
| Exact, stage A best | `M_full` from the best stage-A solve |
| Exact, variant | `M_raise`, or the seat-symmetric solve |
| Exact, 10 November | `M` from `build_backward_baseline` |
| CALL only | Zero correction |

Own-D1 at 128 trajectories per seat first. Extend promising arms to 256–512
with the same seeds, and report paired differences against the reference.

**Decision rule:**
- Exact table within noise of the learned reference: labelling can be removed
  or demoted. Write up the cost saving per cycle.
- Clearly worse, but well below CALL only: try a small set of exact tables with
  opponent choice (Brown, Sandholm and Amos 2018 style) before concluding.
- Close to CALL only: the learned table captures range-dependent value that a
  history-blind continuation cannot. Keep labelling.

## Stage C (only if A or B look promising): search tree plus graph, solved together

- Keep the full-history SoG search tree near the decision.
- Below the frontier, attach the last-claim graph instead of `M`, and run CFR+
  over both together.
- Each leaf enters graph node `(c′, m)` with joint reach equal to the outer
  product of its two ranges (times `d`). Leaves landing on the same node add up.
- Leaf values come back as hand-pair matrices, contracted with the other
  player's leaf reach.

The continuation is then re-solved for the current search's ranges, with no
table and no training. Cost per update is roughly the existing tree plus one
graph pass. Gadget, exact tails and growth stay unchanged.

**Design review with the user before writing code for this stage.**

## Deliverables

- `scripts/pbs_last_claim_game.py`: solver, fixed-policy evaluator, table export.
- `scripts/test_pbs_last_claim_game.py`: checks 1–5 above.
- `scripts/run_pbs_last_claim_eval.py`: stage A and stage B scoring, resumable.
- Outputs under `artifacts/pbs_last_claim_20261123/`: snapshots, policies,
  tables, logs and a JSON summary. Source hashes go in a receipt.
- Results appended to this document, with CIs, sample counts and wall times.

## Constraints

- Do not pause, preempt or share the GPU with the running coherent-continuation
  learner or its scoring queue without the user's approval. Check what is
  running first (`REMOTE_EXPERIMENTS.md`).
- No git actions. Do not delete artifacts.
- Laptop jobs: one at a time, under `nice`.
- Report negative or unconverged results plainly.

## Execution log: 23 November, exact November 10 leaf and range pilot

### Scope agreed with the user

The user authorized pausing the existing precision evaluations and running:

1. **The saved November 10 policy's exact continuation matrix as the leaf,
   without learning.** The outer resolver still chooses exact CALL or CONTINUE.
2. A **quick feasibility test of the compact policy optimizer with supplied
   starting ranges and claim**, rather than the entire Stage A/B/C programme.

The existing evaluator, its coordinator/watchdog, and the already paused
learner are retained in memory. No scores, openings, labels or artifacts were
removed. A separate recovery watchdog restores the original precision queue
after this finite study, including on failure; it has a 90-minute ceiling from
04:50:43 UTC. The study itself is expected to finish substantially sooner.

### Timing correction

The user's arithmetic objection is correct: four times 5.8 minutes is much
less than 43 minutes. The measured difference is **not just tree size**:

| Same explicit-CALL/CONTINUE engine | Public edges | CFR updates measured | CFR seconds | Total seconds |
|---|---:|---:|---:|---:|
| Selective 256k expansion | 264,696 | 4,096 | 325.18 | 346.83 |
| Uniform four-ply probe | 1,024,235 | 128 | 79.51 | 93.04 |

The uniform tree has 3.87 times as many edges but costs 7.82 times as much per
update: approximately **twice the cost per edge**. Extrapolating its measured
128-update rate to 4,096 gives about 42.4 minutes of CFR. That extrapolation is
not a completed 4,096-update benchmark. Wider trees change tensor shapes,
memory traffic and grouping; the precise cause of the additional factor has
not been profiled. In particular, we have **not** established that the current
uniform-tree engine is faster than the earlier ReBel implementation.

### Experiment 1: exact frozen continuation

- Source: `artifacts/pbs55_baselines_20261110/backward_baseline.pt` on the VM.
  This is the policy constructed by backward local solves on November 10,
  with 512 updates per local solve, shared between seats.
- Recompute its full continuation using exact backward recursion over both
  hands. Export actor-relative, **unweighted** payoffs; apply deal/blocker
  weights exactly once in the existing matrix leaf implementation.
- CONTINUE means following that fixed policy, **including its own possibility
  of calling**. It is not a conditional-on-raising value or an equilibrium
  value. The outer leaf separately offers exact CALL.
- Opening: two full plies, 4,096 extra growth edges, two 16-update selection
  passes and 4,096 final CFR+ updates. Later solves: the unchanged 512-update,
  4,096-extra-edge recipe with the existing root gadget and exact-tail rule.
- Score 128 public trajectories **per seat** against the normalized D1 of the
  actual deterministic resolved policy. Integrate compatible private deals,
  use the existing hybrid rollout control, and use the current precision
  study's indexed seeds. Reuse the opening throughout scoring.
- Historical context: CALL-only gap **11.97 pp [9.18, 14.76]** and initial
  learned cycle 3 **2.06 pp [0.59, 3.52]**, both 128/seat. These are historical
  references, not a new paired rerun. The current existing/projected 4k arms
  provide the closer contemporaneous comparison.

At 04:58:23, the exact backup took **0.0297 seconds** on the 5090 and reproduced
the saved chance-weighted payoff tensor with maximum absolute error **0**.
The exported table has **4,175,604 floats**, about **15.93 MiB**. The source
policy has 1,205,400 probabilities. There is no teacher collection or fitting.

### Experiment 2: supplied-range pilot

Four independent, cold uniform initializations, each 2,048 compact-policy
updates: latest claim index 24 with P1 to act and index 48 with P2 to act,
each under neutral and tilted initial likelihoods. The latter multiply P1
likelihoods by `exp(0.6 * count(rank 0))` and P2 likelihoods by
`exp(1.1 * count(rank 5))`. Multiply those factors by the compatible deal
matrix and normalize to form the starting joint distribution. These are
**synthetic diagnostic PBSs**, not a claim about frequently reached positions.

This reuses the existing occupancy-based regret-matching optimizer on the
compact policy graph. Both seats update simultaneously; policy averages use
linear iteration and occupancy weights. It is **not** an implementation of
the original proposal's alternating perfect-recall CFR or a certificate of
an exact equilibrium. Exactness refers to fixed-policy values, occupancies
and behavioral derivatives. We preserve separate seat policies and payoffs;
we do not symmetrize a range-specific solution after optimization.

Report current and averaged policies at 128, 512 and 2,048 updates, their
exact self-play values, terminal mass, and the best improvement from changing
all own-hand actions at **one public node**, holding everything else fixed.
The latter is an exact local deviation diagnostic, **not whole-game
exploitability**. Save the resulting policies and root payoffs for inspection.

### Validation and reproducibility

- Nine relevant CPU tests passed, including independent full-tree value
  enumeration, finite-difference derivatives for either starting actor,
  terminal mass conservation, and directly realizing the reported local
  deviation gain. Blocker-impossible starting deals are rejected.
- Sixteen tiny-game updates agreed between float64 CPU and float32 CUDA to
  maximum probability error **1.99e-8**.
- The frozen November 10 continuation passed seat-transpose/zero-sum,
  legality, normalization, boundedness and saved-payoff checks.
- Existing opening-cache parity checks run before scoring.
- Code: `scripts/pbs_last_claim_range.py`,
  `scripts/run_pbs_last_claim_leaf_study.py`,
  `scripts/control_pbs_leaf_study.py`; tests in
  `tests/test_pbs_last_claim_range.py`.
- Outputs: `artifacts/pbs_sog_learning_lab_20261121/last_claim_leaf_20261123/`.
  See `checks.json`, `range_results.json`, `events.jsonl`, `status.json`,
  `nov10_exact/config.json`, `opening.pt`, `matches.jsonl` and `result.json`.
- Uploaded source bundle SHA256:
  `004fdd0f7a4e7d127ddacfaff8719b5243abeae0c8ba32a81cd0e0a5d89f6823`.
- VM 61054688, worker 279023. Dashboard 18813 selects this study while it runs,
  then returns to the preserved precision queue. No production solver edits.

### Completed range-pilot results, 04:59 UTC

All four 2,048-update solves completed. Times below exclude approximately
0.1 seconds of CUDA-graph compilation per case and the small reporting cost.
The deviation columns are changes in win probability, in **percentage points**.

| Starting claim index / actor | Supplied ranges | Solve seconds | Best one-node gain, P1 | Best one-node gain, P2 |
|---|---|---:|---:|---:|
| 24 / P1 | Neutral | 10.68 | 0.0282 | 0.0095 |
| 24 / P1 | Tilted | 10.68 | 0.0471 | 0.0317 |
| 48 / P2 | Neutral | 7.03 | 0.0003 | 0.2477 |
| 48 / P2 | Tilted | 7.03 | 0.0003 | 0.0725 |

These are the **averaged** policies. For the neutral claim-24 case, P1's best
one-node deviation fell from 1.111 pp at 128 updates to 0.159 at 512 and
0.028 at 2,048. For neutral claim 48, P2's residual 0.248 pp at 2,048 shows
that this budget does not uniformly finish optimization. No global
best-response or equilibrium certificate was computed.

Changing the prior moved the root distribution by mean per-hand total
variation **0.288** at claim 24 and **0.0296** at claim 48. This is an
unweighted average over own-hand rows, not a whole-game behavior percentage.
The optimizer does respond to ranges; retaining those ranges costs little
for one compact solve. Solving a different compact game at every frontier,
or every outer CFR iteration, would multiply the cost and is not established
by this pilot. Frozen-policy backups alone remain roughly 0.03 seconds.

**Experiment 1 is still scoring.** Its complete opening has been built and
saved; the actual-D1 evaluation started shortly after 05:00 UTC. The scorer
uses 128 trajectories per seat and saves every trajectory. No strength claim
is made from its first few samples.

### Completed exact-leaf score and dashboard repair, 05:15 UTC

The frozen November 10 matrix experiment finished all **128 trajectories per
seat**, using the actual-policy D1 and hybrid rollout control described above.

| Policy | P1 win, 95% CI | P2 win, 95% CI | Own-D1 gap, pp, 95% CI |
|---|---:|---:|---:|
| November 10 exact continuation + explicit CALL | 42.500% [41.132, 43.867] | 49.841% [47.662, 52.019] | 7.660 [5.088, 10.232] |

Opening construction took **95.34 seconds** for 6,647 edges and 4,096 final
updates; scoring took **742.66 seconds (12.38 minutes)**. The matrix backup
remains only 0.03 seconds. The historical CALL-only gap was 11.97 pp and
learned cycle-3 gap 2.06 pp: this frozen continuation does not reproduce the
learned candidate's strength in this test. Its P1 score is particularly weak.
These historical comparisons use different seed panels; no paired significance
claim is made here. The whole-game score is still an approximate-D1 diagnostic,
not an exact exploitability measurement.

The finite coordinator resumed the saved precision evaluator automatically.
No new learning or pilot was added. The result was downloaded to
`artifacts/pbs_last_claim_leaf_20261123/nov10_result.json` locally.

Dashboard 18813 had two display errors: it only read finalized `result.json`
files, and it only displayed the selected study directory. This left the
current table empty while hiding earlier opening comparisons. The monitor
now retains both studies and reads appended per-trajectory scores. It shows
per-seat counts, confidence intervals and provisional status, with missing
seats explicitly pending. The combined gap waits for samples from both seats.
The larger-opening results remain visible after switching studies.
Only the dashboard publisher was restarted; ongoing evaluations were untouched.
Two monitor regression tests and live browser checks (including partial seats,
refresh, zoom and mobile layout) passed without browser errors.

### Range-dependent follow-up, 23 November 06:00 UTC

The user authorized further work and an overnight queue. The next experiment
keeps every frontier PBS separate and constructs its own compact continuation
policy. A frozen-reference-belief backward pass replaces the costly iterative
compact solve. This changes the approximation; it is not an equilibrium claim.
Full details, timings, validation, live scores and the automatic precision/
learning handoff are in [the range-conditioned continuation report](2026-11-23_05-45-00_range_conditioned_continuation.md).
