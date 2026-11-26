# Exact early attacks on the retained search opening

## What this study established

- **We now have a cheap, exact restricted attack diagnostic.** Once the shared
  opening is saved, scoring takes seconds on CPU, integrates every hand and
  hidden opening iterate, and needs no sampling confidence interval.
- **The learned correction has mixed effects.** At the same 512 opening updates,
  HALF0 to N006 improves the P1 restricted score from 51.4146% to 52.1745%, but
  worsens P2 from 48.2365% to 46.6983%. Fixed-opponent parity hid this difference.
- **More local iterations help, but only solve the chosen continuation model.**
  N006 improves monotonically across its saved 152-512 update averages; CALL-only
  is nearly converged at 2,048 and has very different seat strengths.
- **Neither more caching nor larger batches supplied a large speedup.** The
  expensive P1 attack reaches many public prefixes; larger tested batches gave
  modest gains. Exact opening controls supplied modest additional variance
  reduction on the independent P2 pilot.
- **A new representation check found a real but unproven-to-be-important defect.**
  Some network head pairs cannot arise from any bounded payoff matrix consistent
  with the deck. A simple correction shrinkage repaired consistency but worsened
  target RMSE. It is not a ready-made policy improvement.

These are diagnostics of frozen N006 (fit 6), not a claim about all ReBeL-like
agents, later fit 18, A011 or B005. The full D1 precision campaign remains active.

## Question

Does the suspected N006 weakness already exist before its opening block ends,
or must an attacker reach uncertain later solves to exploit it? Can we get a
useful precise evaluation without repeatedly rebuilding hidden-state search?

This is a finite diagnostic while the authorized larger D1 campaign continues.
The first calculation uses CPU matrix operations on its saved opening bank;
it does not pause or modify the GPU worker, defender or D1 attacker.

## Restricted attacker, full-game score

N006 commits to its privately sampled four-ply opening. We stored the linear
average of each player's **own realization reach times action probability**
over all512 opening iterates. These moments permit exact expected-payoff
calculations against any opponent acting inside that block, without revealing
the actual hidden iterate. A plain pointwise strategy average is insufficient.

- Against N006 as P1: optimize P2's first response, then make P2 always CALL.
  All games end by action4, so N006's later policy is never needed.
- Against N006 as P2: optimize P1's first and second decisions, then always
  CALL. All games end by action5, just after N006's second opening decision.
- Shorter controls: always CALL against N006 P1; optimize only the opening
  and then CALL against N006 P2.

Each maximum is taken **after integrating the defender's hidden hands and
private iterates**, separately for the attacker's own hand and observed public
history. There is no determinization or access to the opponent's cards.

The resulting score is a valid whole-game score against a restricted legal
attacker. No neural leaf values or forced defender actions are used for scoring.
It has no Monte Carlo CI, although the saved source moments have float32
roundoff. It is not the full receding D1 score or exact game exploitability.
The optimized early attacker may be stronger or weaker than receding D1.

## Validation and implementation

`scripts/pbs_opening_call_attack.py` performs terminal payoff contractions
grouped by claim, then backward sums at defender nodes and maxima at attacker
nodes. It uses unnormalized counterfactual weights and preserves compatible
deal probabilities. Only the last defender decision assumes a following CALL,
which is an actual action imposed on the attacker, not a leaf fiction.

Eleven tests pass, including independent recursive enumeration of every hidden
iterate and hand in a small random game. They cover both seats, both horizons,
asymmetric chance weights/payoffs and monotonicity when the attacker gains an
additional decision, published hybrid-table unpacking, realization-equivalent
average reconstruction, fixed attacker choices and the control-variate identity.
Production uses two CPU threads. Runner: `scripts/audit_pbs_opening_attack_20261117.py`.
Artifacts: `artifacts/pbs_opening_audit_20261117`.

## Results and interpretation

### Matched comparison: N006 versus hybrid152k

All entries below are **defender win percentages**, not attacker wins.

| Defender seat / attacker's permitted play | N006, 512 opening updates | Hybrid152k |
|---|---:|---:|
| P1 / P2 always CALLs | 90.1545% | 81.0906% |
| P1 / P2 optimizes first response, then CALLs | **52.1745%** | **49.5013%** |
| P2 / P1 optimizes opening, then CALLs | 49.1316% | 50.0053% |
| P2 / P1 optimizes first two decisions, then CALLs | **46.6983%** | **48.9889%** |

The added attacker decision costs N006 P2 **2.4333pp**, versus **1.0164pp** for
hybrid. Against the longer restricted attacker, N006 P2 is **2.2906pp worse**
than hybrid. This exposes a concrete weakness entirely inside its retained
opening, without requiring beliefs or values from any later re-solve. N006 is
better on the restricted P1 test; this is not a general ranking of the agents.

P1's 52.17% does **not** confirm the old noisy ~35% receding-D1 pilot. That
attacker can raise again and force a later N006 solve, which this exact test
does not include. The larger independent D1 campaign is still necessary.
Equally, 52% against a restricted attacker does not certify low exploitability.
The two scores do give a **lower bound** on the full-game gap, because unrestricted
best responders can do at least as well as these legal restricted attackers:

`full gap >= max(0, 100% - restricted P1 wins - restricted P2 wins)`.

This gives **at least1.1272% for N006** and **at least1.5097% for hybrid152k**,
up to the source floating-point precision. These are floors, not estimates of
the full gap; their ordering does not rank the agents' actual exploitability.

Computing P1's restricted best response takes about **0.25 CPU seconds**, and
P2's takes **3.5 seconds**, using two threads after the opening is loaded.
The N006 audit, including loading/checksum/tree construction, took10.3s;
hybrid unpacking plus all four scores took25s. This is an inexpensive diagnostic
we can retain whenever a shared opening is already being solved.

![Exact restricted opening scores and CFR convergence](../../figures/pbs_exact_opening_attack_20261117.png)

### Does more opening CFR compute help N006?

The bank also retained the correctly reach-weighted average strategies at
eight intermediate iterates. Reconstructing their realization weights gives
the same opening-game behavior as privately mixing iterates1..T with linear
weights. This is **not** averaging action probabilities without reach weights.
The network is frozen throughout; these are search budgets, not learning rounds.

| Opening updates | P1 vs optimized first response, then CALL | P2 vs optimized first two moves, then CALL |
|---:|---:|---:|
| 152 | 51.4749% | 45.9714% |
| 200 | 51.6874% | 46.1607% |
| 271 | 51.8864% | 46.3548% |
| 339 | 52.0161% | 46.4847% |
| 390 | 52.0836% | 46.5691% |
| 428 | 52.1190% | 46.6254% |
| 446 | 52.1345% | 46.6456% |
| 500 | 52.1676% | 46.6915% |
| 512 | 52.1745% | 46.6983% |

Both improve monotonically over the saved budgets, with diminishing gains.
P2 improves0.727pp from152 to512. Thus extra local search is demonstrably useful
on this metric, but these observations do not establish its eventual plateau
or guarantee improving whole-game D1 scores. All eight intermediate analyses
took60.4 CPU seconds; no opening solve was repeated.

### Five-minute GPU control: CALL-only opening convergence

A finite experiment suspended the precision worker in RAM, solved the CALL-only
opening, and resumed precision afterward. The saved worker state and cache were
retained. A `finally` handler plus separate watchdog protected resumption; an SSH
disconnect after completion was checked directly and the worker was running.
No learned model or production evaluation definition changed.

| Opening updates | P1 restricted score | P2 restricted score | Cumulative GPU solve time |
|---:|---:|---:|---:|
| 128 | 47.6388% | 52.4180% | 8.5s |
| 512 | 47.9186% | 52.8570% | 33.9s |
| 2,048 | 47.9367% | 52.9256% | 135.5s |
| 4,096 | 47.9371% | 52.9307% | 271.0s |

Total including setup and CPU exact scores: **295.1s**, peak8.51GiB allocated
GPU memory on the replacement5090. Each budget retains the linear pre-update
iterate mixture used by the deployed CALL agent.

CALL-only is almost converged by2,048 on this metric: doubling to4,096 changes
P1/P2 by just0.0004pp/0.0051pp. Its different strengths from N006 show that the
continuation assumption changes the policy substantially. More iterations
cannot, by themselves, fix a wrong continuation model. However, the restricted
attacker is particularly compatible with CALL leaves, so these numbers do not
establish that CALL-only is the better whole-game agent.

### Matched half-mixture baseline versus its learned correction

The same production current-belief HALF0 opening was solved at 512 updates,
retaining whole-block private-iterate sampling and realization averages.
It took approximately **12.9 GPU minutes**, including the exact CPU checks;
peak allocated GPU memory was 15.59 GiB. The main precision process was held
in RAM and automatically resumed after the bounded diagnostic.

| Policy / opening budget | P1 restricted score | P2 restricted score |
|---|---:|---:|
| HALF0, 128 | 50.7474% | 47.7217% |
| HALF0, 512 | **51.4146%** | **48.2365%** |
| N006, 512 | **52.1745%** | **46.6983%** |
| Correction's difference at 512 | **+0.7599pp** | **-1.5382pp** |

The correction is not uniformly beneficial, even before the policy reaches a
new block. This is stronger evidence than a slightly worse head-to-head result
against one fixed hybrid. It still does not establish which whole-game agent
has lower exploitability: the permitted attack families are deliberately limited.

This comparison also prevents an overly simple interpretation of the old P1 D1
pilot: the learned opening itself improved against this short attacker. If the
full P1 weakness is confirmed, later response quality and the handoff become
particularly important to inspect.

### Can exact opening integration reduce D1 evaluation variance?

Let `Y` be the full-game score and `Z` the score from the same saved opening
trajectory if the attacker switches to CALL. Its mean `mu` can be calculated
exactly. Then `Y - Z + mu` remains an unbiased full-game estimator. Existing
action controls after the saved prefix can also be retained; prefix controls
are subtracted to avoid paying for the same early randomness twice.

For this control, use the **actual frozen D1 early choices**, not the stronger
optimized two-decision opening. Its exact P2 continuation-to-CALL mean is
47.9889%, whereas the stronger opening attacker gives46.6983%. The cached D1
opening decision agrees with the exact one-step objective; its discrepancy is
not an argmax implementation error.

On the independent 64-trajectory P2 pilot, the existing reply control has
variance0.007825. Adding the exact-opening residual construction reduces it
to0.007287: about **7% less variance**, not a large saving.

There is also an exact probability of surviving the saved prefix: **26.2650%**
for N006 P2 and **73.9397%** for N006 P1 against this D1's early choices. Therefore
we can estimate only the remaining residual, conditional on survival, and weight
it by that known probability. On the same P2 pilot, the estimated standard error
falls from 1.106pp to 0.944pp, approximately **27% less variance**, using the
19 surviving trajectories. That is useful, but not an order of magnitude.

At this comparison only three P1 pilot trajectories had finished; no variance
conclusion is supported for that seat. No estimator, coefficient or allocation
change was applied to the live run.
These pilot comparisons are not new final D1 confidence intervals.

### How concentrated is the expensive P1 evaluation?

Under the live attacker's frozen first reply, exact integration gives:

| Fraction of surviving three-raise prefix probability | Public histories required |
|---:|---:|
| 50% | 240 |
| 80% | 739 |
| 90% | 1,125 |
| 95% | 1,473 |
| 99% | 2,993 |

There are 46,973 histories with probability above 1e-12. Among 1,024 IID whole-game
draws, the expected number of distinct surviving prefixes is approximately 498;
among 2,048 it is 775. This is concentrated, but not a handful of repeatedly
reused roots. Each prefix can require many candidate response queries, each
with eight different prior private block states. Prefix caching helps over a
large campaign, but does not make the initial trajectories cheap.

This measures public probability, not strategic difficulty, and does not merge
distinct private-state beliefs at the same history. It supports targeted work
on a consequential subset, without supporting a claim that all other roots are
irrelevant against a stronger attacker.

### Batched query and numerical checks

Two bounded GPU sweeps used frozen N006 and saved PBSs, without changing its
production attacker or score definitions. At each latest claim below, the first
sweep processed 32 distinct PBSs (four histories, eight prior-state particles).

| Latest claim (one-based) | Batch 4 | Batch 8 | Batch 16 | Batch 32 |
|---:|---:|---:|---:|---:|
| 23 | 38.53s | 36.31s | **35.77s** | 36.25s |
| 41 | 14.36s | 12.32s | 11.73s | **11.40s** |

Gains over batch 4 were approximately 1.08x and 1.26x. This sample does not show
the hoped-for 10x opportunity from increasing this batch dimension.

A second sweep compared batch 1 (the scoring path's reference) with batches 4/8
on 16 PBSs per claim. Batch 4 changed the attacker-hand-weighted D1 raise-value
estimate by **0.0756pp RMS at claim 23** and **0.0783pp at claim 41**; the maximum
individual value differences were 0.251pp and 0.332pp. Some action probabilities
moved much more than these value averages. We have not proved these are all ties.

Thus integrating all fresh iterates is exact for that batched numerical solve,
but not necessarily bit-identical to the batch-1 policy used in independent
scoring. This is another attacker-model approximation, alongside its eight
past-state particles. It can weaken attacker construction; it does **not** give
the attacker hidden scoring randomness or invalidate its independent game scores.
No batching or numerical changes were silently applied to the active campaign.

A CPU work audit also checked exact-zero frontier pruning. At opening iterate
500, 88.6% of rows still had nonzero opponent range for the P1 update, and 34.2%
for the P2 update using the pre-update policy as a proxy. Only 2.93% had both
ranges identically zero. Joint/own reach zero is not enough to discard a
counterfactual update. Phase-specific pruning may save some work, but this is
not a demonstrated order-of-magnitude gain; refresh-4 cache reuse also requires
care when an inactive row becomes active again. No pruning was implemented.

### Does training simply omit the attacked opening?

The optimized P1 attacker chooses the lowest high card on **66.85%** of deals.
N006 itself opens there22.91% of the time. The latest saved replay contains
that opening in roughly22–30% of its larger cycles' ply-four rows: for example
8,649/28,390 in cycle1 and5,944/26,500 in cycle2.

Thus this is not an unseen public opening. The later histories, ranges, hand
weights and teacher quality can still be wrong. This is a public-history
coverage proxy, not a measured value error. The audited replay is the latest
fit18 checkpoint, **not exactly N006's earlier fit6 training dataset**.

### A cheap game-specific bound beyond the opening

If the attacker raises to the highest true claim in the actual deal, it wins
regardless of the defender's next action: a CALL loses immediately; any higher
raise is false and can be CALLed. We can integrate the probability of this event
over unknown defender hands before choosing an action for each attacker hand.
This does not reveal the defender's cards to the attacker.

Allowing P2 this option on action4 improves its guaranteed win lower bound
against N006 P1 from47.8255% to48.3134%. Equivalently, N006 P1's win rate against
that legal attacker is **at most51.6866%**. This is a bound, not an exact score.
The computation took3.26 CPU seconds. It is too loose to explain the noisy full
D1 result, but illustrates a useful way to exploit the game's exact terminal
structure without pretending an unknown continuation always CALLs.

Combining this guaranteed attacker result with the exact P2 restricted score
strengthens N006's full-game gap lower bound to
`100 - 51.6866 - 46.6983 = 1.6151%` (unrounded value1.615109%).
No assumption that the game's value is50% is required for this combined bound.

A further 4.49s CPU calculation froze that attacker and gave the unknown P1
suffix an optimal fifth-action response, conditional on its own hand and public
history. This respects information sets instead of letting the defender see
both hands. It tightened the P1 upper bound only to **51.6845%**, hence the gap
floor to **1.6171%**. The negligible gain is useful negative evidence: this
particular certificate is already nearly limited by its conservative attacker,
rather than by ignoring the defender's imperfect information.

### Do both neural value heads describe a possible joint outcome?

Let `P(x,y)` be the normalized blocker-corrected joint deal distribution at a PBS.
If the two predicted conditional payoff heads are `v0(x)` and `v1(y)`, there must
exist some joint P1 winning mass `W(x,y)` satisfying

```
0 <= W(x,y) <= P(x,y)
sum_y W(x,y) = P0(x) * (1 + v0(x)) / 2
sum_x W(x,y) = P1(y) * (1 - v1(y)) / 2
```

Bounds and weighted zero-sum ensure some necessary conditions, but do not ensure
all these constraints simultaneously. A small max-flow test checks this stronger
necessary condition. It still does not guarantee an outcome realizable by legal
game policies, or accurate equilibrium values.

We sampled 24 held-out rows at each of public plies 4, 6 and 8 from the latest
replay, retaining its actual compatible-hand distributions. Integer flow uses
a conservative rounding-error allowance; artificial feasible and impossible
cases pass independent sanity checks.

| Values on the same 72 PBSs | Proven inconsistent rows | Weighted target RMSE | RMSE after conservative repair |
|---|---:|---:|---:|
| Saved search teacher | 0 | -- | -- |
| HALF0 | 0 | 0.17598 | -- |
| N006 correction | 25 | 0.10235 | 0.10504 |
| Latest fit 18 correction | 19 | 0.08042 | 0.08437 |

The repair moves a whole PBS's pair of heads toward HALF0 until this consistency
test passes. It worsened prediction accuracy, so **do not adopt this repair** on
the evidence here. The network is substantially better than the baseline at
matching these targets, and the later network is better than N006 on this common
panel. That does not establish corresponding playing-strength improvements.

The largest certified mismatch in required joint winning mass was 0.877pp for
N006 and 0.764pp for fit 18. These are feasibility deficits, **not exploitability
estimates**. Most were much smaller; weighted zero-sum errors were below 3e-7.
This is a genuine structural output issue, but not evidence that it explains the
full performance plateau. A jointly consistent payoff representation is worth
a targeted future test only if its inference cost remains acceptable.

The complete CPU screen, including repair tests, took 7.1s. Script:
`scripts/audit_pbs_joint_value_feasibility_20261117.py`.

### Next decision

1. Retain this exact restricted test alongside fixed-opponent and full D1
   scores. It exposes early weaknesses cheaply and respects hidden iterations.
2. Use the now-completed HALF0/N006 comparison to focus on correction quality
   at the opening frontier, especially P2. It is not enough to show lower RMSE
   or parity against hybrid152k.
3. Let the independent D1 pilot finish before committing to its final precision
   budget. P1 remains expensive because an attacker raise crosses into many new
   defender solves; exact opening integration does not remove that cost.
4. For algorithm research, compare extra convergence with strategically chosen
   frontier expansion. Keep all actions and whole-block commitment. Measure
   where added depth changes an important response, including attacker-induced
   branches; self-play frequency alone is insufficient.
5. Do not return to broad representation sweeps or longer training solely on
   the strength of lower RMSE. First establish whether stronger frontier targets
   improve these attack scores and then the whole-game evaluation. The new
   head-consistency defect deserves a specific test, not an automatic rewrite.

### What I would try next, and why

The highest-value next algorithm test is **more useful search, rather than more
identical rounds**: a small equal-time comparison of additional updates against
extra response-pair depth on the opening frontier. Use HALF0 as a stable starting
point, preserve every legal action, and keep private block commitment intact.
Choose expansion from decision sensitivity plus counterfactual/attacker reach;
do not select it using only the actual dealt hand or nearest claim IDs.

This must improve on the already-run adaptive CALL experiment: its 256 selected
roots represented only 2.383% of initial game probability despite a 200k extra-edge
budget. Repeating that selection is unlikely to answer the question. Measure
how much probability and counterfactual influence actually receives more depth.

The cheap exact attacker provides immediate, deterministic feedback for that
test, while whole-game fixed-opponent and D1 scores protect against optimizing
only the short diagnostic. If deeper search helps, its stronger frontier targets
can then train the correction network. If it does not, we have separated horizon
from fitting instead of spending another night ambiguously changing both.

The main D1 campaign continues unchanged, followed by its already-authorized
learner resume. No new long training run was launched by this study. Finite GPU
tests used protected pauses; CPU analyses used one or two threads and saved only
small summaries on the laptop. All production policies, private scoring draws,
attacker definitions and confirmation-sample rules were retained.

Small JSON results are retained in `docs/data/pbs_exact_opening_audit_20261117.json`;
the figure can be rebuilt from that bundle without any checkpoint or opening bank.
