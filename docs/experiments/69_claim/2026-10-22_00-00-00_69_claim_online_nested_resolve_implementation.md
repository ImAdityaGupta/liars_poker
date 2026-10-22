# 69 claims: on-demand nested resolve implementation

**22 October 2026.** The first runnable part of an online resolver is in
[`run_cfr69_online_response_pilot.py`](../../../scripts/run_cfr69_online_response_pilot.py).
It solves one P1 public response root at a time. Its
[`ContinuationValueService`](../../../scripts/cfr69_continuation_service.py)
generates the continuation values requested at that root, using batched policy
rollouts. It can cache sparse requests, computes immediate calls exactly, and skips
rollouts when P1's new claim is the final claim. No full-game leaf table is
created.

## Local game and reference

The caller supplies an even-length public claim history ending with P2's claim.
P1 chooses to call or make a higher claim. If P1 raises, P2 chooses B, J, or
immediate call at the resulting leaf. B and J mean P1 follows B and P2 follows
the frozen policy from then on. The sampled B/J payoffs are frozen while GPU
CFR+ solves P1's hand-indexed response, P2's per-hand root entry choice, and
P2's per-hand menu choice. The root opt-out target is the menu-restricted best
response against the current P1 reference response. The guard therefore applies
to this *estimated restricted game*; it does not prove whole-game safety.

At the first response, counterfactual hand-pair weights include the exact deal
probability and P22's opening probability for P1's hand. They omit P2's raise
probability, so the guard does not assume a fixed conditional P2 range. At a
later root, `--prior-response` loads the previously solved response table and
multiplies P1 reach by the probability of the P1 action in the observed public
history. P2's actions remain excluded from the counterfactual weighting. Since
this pilot cuts immediately after each P1 response, B is the continuation
reference at the next P1 root.

The local value tensor is transient and has shape
`[P1 actions, P1 hands, P2 hands, P2 options]`. Saved results are the compact
hand-indexed response, root entry, and menu strategies, plus timing and
diagnostic metadata. A future runtime wrapper can invoke the same resolver at
each P1 decision and pass each solved response into the next root's reach
calculation.

## Laptop smoke checks

The local laptop has CPU PyTorch only; these are wiring and sign checks, not
GPU throughput or policy-quality results. The value service's synthetic test
checks P1/P2 payoff signs, public history handling, duplicate requests, exact
final calls, and cache eviction. A two-root run used P22+B, two rollout
replicates, and 20 CFR+ iterations:

| Public root | Sampled continuation queries | Value collection | CFR+ solve | Saved result |
| --- | ---: | ---: | ---: | --- |
| `(63,65)` | 55,240 | 18.56 s | 0.32 s | `artifacts/cfr69_online_response_smoke_20261022_first/` |
| `(63,65,66,67)` after solved raise to 66 | 0 (final-claim calls exact) | 0.72 s | 0.17 s | `artifacts/cfr69_online_response_smoke_20261022_second/` |

The second root's hand-pair support had 7,440 entries after incorporating the
saved first response. Its normalized P1 hand range differed from the B-reach
range by 0.753 total variation, despite the first response's small average
strategy change. This is possible because the history is exceptionally rare:
P1's counterfactual reach mass is only `2.29e-9`, excluding P2's action
probabilities. The range shift is a wiring check, not a strategic gain. The
first root's tensor had shape `[4,126,126,3]`;
the second had `[2,126,126,3]`. Their estimated training-menu guard gaps were
nonnegative within numerical tolerance. These tiny solves had little strategy
change and are **not evidence of improvement**; they establish the nested data
flow. An independent held-out value set and complete-game evaluation remain
necessary before judging policy quality.

## Compute priorities

At the nonterminal `(64,66)` root, two-replicate CPU collection initially took
5.16 s, of which 3.19 s was actual suffix inference. Bypassing Python key
objects and a redundant value cache for dense one-root collection reduced
collection to **3.16 s**, of which 3.13 s was suffix inference. The solve took
about 0.23 s for 20 guarded CFR+ iterations. The expensive part scales with
the number of distinct continuing hand-pair/action/option leaves and rollout
replicates. The implementation batches suffix inference, integrates calls
analytically, uses a vectorized direct path for a complete local root, and
retains a bounded cache for sparse repeated queries.

## 5090 benchmark and held-out guard check

The existing R1 table builder was suspended only during bounded benchmarks,
then resumed by [`benchmark_cfr69_online_on_vm.sh`](../../../scripts/benchmark_cfr69_online_on_vm.sh).
All nine builder processes were confirmed running afterward; worker 0's durable
public index advanced from 21,122 to 23,562 by 23:56:14 UTC. The VM
remains rented. The complete benchmark snapshots and logs were copied and
checksum-verified at `artifacts/cfr69_online_response_gpu_20261022/` on the
laptop. The runner was tested with 100 and 1,000 CFR+ iterations.

| Root | Training rollouts per leaf | Continuation rollout rows | Value collection | CFR+ solve | P1 strategy TV from B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Late `(64,66)` | 16 | 0.442 million | 0.85 s | 0.15 s (100 iters) | 0.0001 |
| Middle `(10,20)` | 4 | 5.27 million | 4.81 s | 0.12 s (100 iters) | 0.1343 |
| Early `(0,1)` | 4 | 7.48 million | 7.94 s | 1.09 s (1,000 iters) | 0.2893 |
| Early `(0,1)` | 16 | 29.91 million | 25.43 s | 1.10 s (1,000 iters) | 0.2522 |

The middle root has 14,020 supported hand pairs and 49 legal P1 actions; the
early root has 14,160 pairs and 68 actions. These times include exact call
columns and preparing the transient value tensor. Suffix inference itself took
3.61 s for the middle root and 19.19 s for the 16-replicate early root.
Consequently, GPU CFR+ is cheap compared with values even at 1,000 iterations.

The guard must be checked on **new** continuation samples. The measured margin
below is, per P2 hand, P2's menu-restricted best-response value against the
reference minus its value against the solved response. Positive favors P1.
Both policies are evaluated on the same held-out value tensor. A negative hand
means the empirical guard failed for that hand.

| Root | Train reps / held-out reps | Smallest held-out hand margin | Hands below −0.0001 | P2-hand-weighted margin |
| --- | ---: | ---: | ---: | ---: |
| Middle `(10,20)` | 4 / 16 | +0.00053 | 0 | +0.02796 |
| Early `(0,1)`, 1,000 iterations | 4 / 16 | −0.02434 | 40 | −0.00162 |
| Early `(0,1)`, 1,000 iterations | 16 / 64 | −0.00837 | 25 | +0.00080 |

At the early root, 100 CFR+ iterations had 10 material negative margins even
on the **training** tensor; 1,000 iterations removed those material training
violations. More rollout samples also improved held-out results, but the 16/64
run still failed for 25 P2 hands. The root gadget is therefore **not empirically
safe here**. Its mean P2 entry probability was about 0.00027 in the 16-rep
early solve, while P1's response changed substantially; low entry probability
is not an acceptance certificate. These are restricted-menu, Monte Carlo
tests, not whole-game exploitability results.

The next implementation step should keep the fast batched values but add a
calibrated uncertainty margin or targeted re-sampling of hands/actions near
the guard boundary, then check again on independent samples. Once the
one-response guard is reliable, extend the local game through P2's next real
action and P1's following response, followed by whole-game evaluation against
a fresh responder. Repeated online re-resolves also need the current composite
P1 reach and continuation reference at each later root.
