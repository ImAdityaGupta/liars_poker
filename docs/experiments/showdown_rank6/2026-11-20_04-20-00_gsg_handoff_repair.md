# GSG handoff repair: updates, learned leaves and opponent support

<!-- readable-overview -->

## Read this first: what is running and why

**This is an evaluation study, not a new learning run.** The question is whether
GSG's attacked play improves when we rebuild the *whole policy*, including its
opening, using frozen A011 learned continuation values, modified CFR-AVG and
more solver updates. Merely replacing a local decision after the old opening
did not fix the selected bad handoffs.

### Two distinct experiments

| Experiment | Status and purpose | What its numbers mean |
|---|---|---|
| Six saved handoff positions, 11 variants each | Complete: 66 local comparisons. Diagnose the original failure. | Probability the local policy chooses CALL, and CALL value under assumed versus actual attacker beliefs. **Not game win rates.** |
| One rebuilt candidate, evaluated in both seats | Whole-game scoring in progress, with resumable records. Test whether changing the complete policy helps. | Candidate win percentages with approximate 95% sampling intervals. **Not full D1 exploitability.** |

At the six selected handoffs, CALL would win 96.98% on average against the
actual attacker range, but the carried beliefs valued it at 30.21%. More local
updates, different leaves or full hand representation barely changed the
decision. This points to inherited beliefs as a major issue *on these selected
positions*, rather than demonstrating a global bug or a universal cure.

### The candidate being tested

- Frozen A011 value network: no fitting and no new labels.
- Four-ply base blocks, with three 32-update growth passes selecting additional
  branches up to depth eight; extra edge budget equals the base tree's budget.
- Modified CFR-AVG; 4,096 opening updates, 2,048 middle updates and 512 from
  latest-claim index 48. Refresh learned residuals every four updates.
- Original 0.0001 hand-mass compression; full support at the opening. Solve to
  terminal outcomes with at most 12 remaining claims.
- Private linear sampling of CFR iterates; commit to the selected block before
  resolving. No access to the opponent's actual private hand or hidden seed.
- Candidate ID: `learned_gsg_o4096_m2048_v2`.

### What would count as progress?

| Opponent | Why include it? | What success would and would not show |
|---|---|---|
| Old GSG short attacker | Re-test the vulnerability that motivated this study. | Better results show that this fixed attack transfers less well. Its model still assumes the old GSG opening. |
| Fresh candidate short attacker | Rebuild the attack's opening model from the new candidate. | This is the more relevant robustness check; its cheap suffix still makes it a restricted attack, not a full own-D1 responder. |
| Hybrid152k | Check ordinary fixed-opponent strength in both seats. | A useful reference match, but winning it cannot certify low exploitability. |
| A011 versus a refined eight-state attacker | Strengthen our reference measurement using 56 additional P1 trajectories. | Helps decide whether the new candidate is competitive with A011; the attack remains approximate. |

The candidate changes several ingredients together. Even a good result would
not isolate which ingredient caused it. Conversely, if only the old attack
looks weaker while the fresh attack still wins heavily, the central robustness
problem remains.

### Queue, counts and dashboard

1. Score **16 games per opponent per seat**: 96 candidate trajectories in total.
   The shared opening has sampled 64 prefixes per seat for the first two
   opponents. The fresh attacker requires another shared pass using its new
   opening model; that is not a restart of learning.
2. Prepare the additional A011 controls and eight construction states; score
   its 56 additional P1 games.
3. Extend the candidate to **32 per opponent per seat**, reusing existing games.
4. Extend to **64** only if neither short attack's P1 upper interval is below
   40%. This is a compute-allocation rule, not a significance test.
5. Finish visibly. Do not resume the old paused own-D1 worker or learning.

[Dashboard on localhost:18810](http://localhost:18810) shows whole-game counts,
explicit opponent names, P1/P2 win percentages and confidence intervals, the
current local solve, and the queue. The completed six-position diagnostic is
separate. All graph axes are labeled; drag/scroll zoom and reset are enabled.

**Reading uncertainty:** intervals measure trajectory sampling noise, not
attacker approximation or policy-selection uncertainty. Rollout controls can
greatly reduce variance against hybrid while helping much less against a bad
attack. One game's adjusted score can lie outside [0, 1]; do not clip it.

### 20 November: latest failure and runtime repair

At 14:09 UTC, `H152_p2_0013` failed with CUDA OOM while ranking branches for a
local solve. The dashboard incorrectly showed only the coordinator's generic
exit-code error. **55 whole-game records, the opening and all prefixes survived.**
The headline "66 comparisons" referred to the completed local diagnostic and
was not current scoring progress.

The failed solve kept almost 9 GiB of CUDA graph workspace alive while running
an independent eager branch-ranking pass. Replaying the full path also exposed
the same unnecessary overlap at final sampled-policy export. The runtime fix
releases graphs before those eager phases and temporarily moves unused
second-half averages/previous leaf values to host memory during branch ranking.
It restores that state exactly. Policies, beliefs, budgets, sampling and
selection formulas are unchanged.

Validation: 27 CPU/CUDA tests passed, including bit-exact branch scores, solver
state restoration and sampled-policy/belief parity. The exact failed position
now completes selection and export: 1,184,489 edges, 220/235 retained hands,
85.52 seconds for the five-update runtime probe (mostly growth/setup), peak
allocated 16.10 GiB and reserved 24.11 GiB. This was a memory test, not a new
policy score. It is the largest by base-edge/hand work among the 107 unfinished
saved opening prefixes inspected. Allocator retries still occurred near the
memory limit; the probe does not guarantee every future position will fit.

Source receipts, original files, the failure traceback, tests and replay logs
are preserved under `artifacts/pbs_repair_20261120/frontier_fix`. The earlier
native SIGSEGV remains a separate, unconfirmed fault; its one-retry policy is
unchanged. No saved experiment artifacts were deleted.


#### Follow-up: full-campaign memory headroom

The 14:48 restart exposed one more peak at 14:50, while preparing CUDA graphs.
The isolated root test had less retained opponent data than the full campaign.
The final fix therefore adds a conservative memory plan: large local solves
still compute on the GPU, but keep exact residual caches in pinned host memory
and avoid captured graph workspaces. Smaller solves retain graphs. It also
initializes zero-regret uniform policies directly, avoiding large, unnecessary
normalization arrays. No action, hand, precision or update budget is removed.

The final largest-root replay took **91.21s** with
**17.93 GiB peak reserved memory**, versus 24.11 GiB
for the earlier narrow repair. This provides about 6 GiB more headroom on the
same GPU. **29 tests passed**, including bit-exact float32 and
float64 policy/belief comparisons between graph mode and host-cache GPU mode.
Release recorded at **2026-11-20T14:56:05Z**; records and source receipts retained
under `artifacts/pbs_repair_20261120/memory_plan`. The queue resumes the same
unfinished game and keeps all 55 previously completed records.


#### 15:27 failure: full-tree temporary lifetimes, not another isolated root

The difficult local game completed after the earlier fixes, and all **64**
first-stage whole-game records were saved. The next failure occurred when
starting the **fresh-attacker opening replay**: leaf feature construction
requested 168 MiB while the process already allocated 23.97 GiB. The stopped
legacy evaluator still owns about 6.12 GiB; it was not resumed or terminated.

The recurring issue was overlapping full-tree arrays and incomplete lifecycle
testing. Individual-root tests had not exercised the opening, its callbacks and
subsequent export together. The repaired implementation now:

- Releases current-strategy reaches before averaged-leaf inference and
  recomputes them for backup with the same operations.
- Gathers frontier hand factors in the existing 16,384-row neural chunks,
  instead of first copying the entire frontier for both seats.
- Bounds backward-pass gathers/products by complete decision nodes, preserving
  each parent's action-reduction order.
- Bounds reach propagation as well: independent raise-edge products no longer
  materialize full-level gathers.
- Installs leaf values before constructing current reaches and frees the
  redundant frontier copy; averaging and normalization use bounded products.
- Releases regret-update temporaries at their last use, and releases query
  engines after every opening callback. Cached attacker answers remain intact.
- Logs allocated, reserved, peak and available GPU memory during production.
- Uses the VM's RAM filesystem for temporary checkpoint decompression when
  sufficient RAM is available. The roughly 7 GiB scratch image no longer needs
  to fit alongside compressed checkpoints on the nearly full experiment disk.

No change to the frozen network, leaf precision/batch size, hand support,
growth budget, CFR updates, private draws or whole-block commitment was needed.

Validation: **40 CPU/CUDA tests passed**. Direct comparisons
with the archived pre-fix engine were bit-exact for sampled policies, beliefs,
regrets and averaged solver state, in float32/float64 and both actors. The full
**2,048,470-edge / 246-by-246-hand opening** was tested with both old
and fresh attacker models loaded, real callback queries, prefix save/load,
checkpoint restoration, frontier evaluation and full moment export. Peak
allocated GPU memory was **19.89 GiB**;
the fresh/cached solve plus callbacks took **63.9s** for
16 diagnostic updates. This is a runtime regression, not a new
playing-strength result. The previous narrow fixes did not meet this test.

Release: **2026-11-20T17:41:26Z**. Sources, original receipt, validation logs,
stage memory profile and hashes of all 64 saved scores are retained under
`artifacts/pbs_repair_20261120/lifetime_fix`. The same evaluation queue resumes
from saved progress. The earlier native SIGSEGV is still not explained by a
captured traceback; it is not claimed to have been diagnosed conclusively.

<!-- /readable-overview -->
## Question and authorization

The user approved a bounded causal study followed by one complete candidate and
independent evaluation. The existing own-D1 worker remains paused with its state
intact. Use VM61054688; do not delete artifacts or resume old training.

GSG is vulnerable to a legal cheap attacker, especially as P1 at its first
continuation handoff. A011 withstands the available attacks much better, but
its actual exploitability remains unresolved. We must distinguish four changes:
HALF0 versus learned continuation values, current-belief versus modified
CFR-AVG updates, 512 versus 2,048 iterations, and opponent-hand support.

## Study design

1. Replay the saved GSG opening prefixes. Preserve their sampled opening,
   belief factors, actual scoring joint distribution and random stream.
2. Save the first handoff inputs. Only public history and carried belief factors
   enter search; the actual attacker-conditioned joint is diagnostic/scoring
   information and must never select a search action or tree expansion.
3. At each handoff, select one GSG topology and hold it fixed for matched
   comparisons. Compare HALF0 at 512/2,048, learned A011 leaves at 512/2,048,
   modified CFR-AVG for the learned leaves, and protected opponent support.
   First use a small predeclared subset, then expand if timings justify it.
4. Report root action changes, modeled values, cost, and actual outcomes under
   the frozen attacker. Local action diagnostics are not whole-game wins.
   Prefix-reused evaluations describe GSG-opening/new-suffix policies, not a
   fully rebuilt policy.
5. Choose one complete candidate only after the checks. Recompute its opening,
   preserve private linear iterate sampling and whole-block commitment, and
   score against the known cheap attack and a fresh approximate attack.
   Use disjoint scoring trajectories. Keep a fixed-opponent reference check.

The initial diagnostic allocation is approximately one to two hours, not a
promise that every arm will be exhaustive. Later allocation follows measured
cost and evidence. Preserve small results continuously and update the dashboard.

## Correctness gates

- Original HALF0 solver parity with the adapter; no change to frozen policies.
- Full-support neural leaf parity with the existing value service.
- Independent modified CFR-AVG arithmetic/realization checks on small trees,
  including alternating half-steps and zero-own-reach hands.
- No actual hands, scoring posterior or hidden scoring iterate in construction.
- Full opponent support must really retain zero-prior opponent hands. Discarding
  zero modeled mass is still pruning; setting a numerical mass budget to zero
  alone is not a full-support implementation.
- Private sampled iterates play their entire selected tree before another solve.
- Python/numerical errors stop visibly. A native SIGSEGV/SIGABRT receives at
  most one fresh-process retry per phase using the saved state; a repeat stops.
  No automatic expensive old-evaluator restart.

## Progress

### 04:18 UTC — machine inspected

CUDA is healthy. GPU utilization is zero; paused82989 retains6.3GiB GPU memory
and93.7GB host memory. Approximately18GiB disk free. New studies will save compact
states/results, not duplicate the63.8GiB opening banks. Original dashboard18810
is running. No new worker was active before this study.

The code review found another meaningful confound: A011 uses modified CFR-AVG
leaf handling; GSG uses current-belief HALF0. Both are now explicit study axes.
No result yet establishes which change repairs the attacked decisions.
### 13:16 UTC - results review and recovered interruption

**Promising against the old fixed attack; no improvement over A011 or low
exploitability has yet been established.** This review freezes 42 completed
trajectory records. The live table below will continue to change.

| Opponent | New policy as P1: wins [95% CI] | New policy as P2: wins [95% CI] | Trajectories per seat |
|---|---:|---:|---:|
| Old GSG-specific cheap attacker | 71.96% [49.61, 94.30] | 49.80% [48.26, 51.34] | 11 |
| Hybrid152k | 49.65% [47.09, 52.22] | 49.51% [47.20, 51.82] | 10 |
| Fresh cheap attacker for this candidate | Pending | Pending | 0 |

These are fixed-coefficient control-variate estimates with approximate normal
sampling intervals. The old attacker retains its model of the original GSG
opening. It is a legal transfer attack, not this candidate's own D1 responder.
Its failure would not establish that another attacker cannot exploit the new
policy. The original GSG scored 22.36% [14.43, 30.29] as P1 against this attack
in the earlier study, so the transfer result is encouraging, subject to the
large uncertainty and changed defender.

The equal-seat hybrid match estimate is **49.58% [47.85, 51.31]**. The interval
combines the independent per-seat trajectory streams. Historical A011 scored
**50.70% [50.47, 50.93]** against hybrid152k. We do not yet have evidence that
this rebuilt policy improves on A011. A fixed-hybrid match also cannot replace
the fresh-attacker test: the original GSG's fixed-opponent matches concealed
the weakness subsequently found by a targeted attack.

#### What the handoff diagnostic actually establishes

At six selected attacked handoffs, the actual CALL win probability averaged
96.98%, while the carried-belief estimate was 30.21%. More local updates,
learned leaves or retaining all hands changed root CALL probabilities very
little. The problem on these positions is therefore not explained by the
local solver needing more iterations. A highly misleading opponent belief
can make a well-solved local game choose the wrong action against the actual
attacker. This can arise in unsafe resolving under deviations; this diagnostic
does not by itself establish a programming bug.

The rebuilt candidate changes its opening, learned leaves, CFR-AVG handling
and iteration budgets together. Its encouraging transfer result cannot tell
us which change helped. It does show why recomputing the complete opening is
a materially different experiment from repairing the suffix at frozen
handoffs. The opponent-belief mixtures remain diagnostics only; no smoothing
was silently added to the candidate.

#### Precision and cost

On these small samples, controls reduced observed variance against hybrid152k
by about 19x as P1 and 11x as P2. Against the old attacker as P1, controlled
and raw variances were essentially equal. Its raw estimate was 66.34%
[43.95, 88.72], versus the controlled 71.96% [49.61, 94.30]. One new trajectory
moved the controlled mean from 63.11% to 71.96%; this estimate is still unstable.
Individual corrected observations can exceed 100%, as this one did; they are
unclipped control-variate observations, not individual win probabilities.
These empirical variance ratios are descriptive, not guaranteed speedups.

The shared opening finished and was saved, taking approximately 113 minutes.
The worker then exited with a native segmentation fault (exit -11) at 08:51 UTC.
The queue remained stopped until this review. No Python traceback identified
the cause. At 13:11 UTC the unchanged authorized queue was resumed with Python
faulthandler enabled. Coordinator201077 / child201078 passed the failed record,
saved two additional scores and continued a subsequent hybrid match on CUDA.
The underlying native-crash cause is still unconfirmed. All completed records,
the opening mean, resumable state and sampled prefixes were preserved.

Next in the existing queue: finish the initial candidate cohort, construct and
score its fresh cheap attacker, then run the additional A011 confirmation.
No new learning experiment or changed policy recipe was launched in this review.
The new A011 confirmation uses a different eight-state attack configuration
from the earlier four-state result; report it separately, not as pooled data.

Small review data: [raw/control-variate summary](../../data/pbs_repair_review_20261120.json).
Earlier attacks: [affordable-attacker study](2026-11-20_01-47-00_affordable_attacker_study.md).
Historical matches: [frozen pairwise matrix](2026-11-13_00-44-02_5v5_frozen_pairwise_matrix_and_precision.md).

### 13:43 UTC - reproducible memory failure fixed; queue resumed

The resumed worker failed again at 13:23, this time with an actionable CUDA
out-of-memory traceback on `H152_p1_0010`. This is a distinct observed failure
from the original 08:51 native SIGSEGV; the original native fault has not been
reproduced and its exact cause remains unconfirmed.

The hybrid scoring path copied the selected pre-update strategy and its belief
weights, then completed an unnecessary CFR update. That update could not change
the exported policy but overlapped its copies with large neural-leaf and backup
allocations. Previously used attacker query engines also retained CUDA graph
workspaces. Running the preceding attacker query followed by the saved hybrid
position reproduced the same failed 76 MiB allocation, including the same
feature-concatenation traceback. The saved position has 969,112 edges and
220/218 retained hands. A host-RAM or disk shortage did not cause this failure.

Changes:

1. Return immediately after copying the selected pre-update strategy. Full
   opening/average streams still complete every scheduled CFR update.
2. Release regenerable attacker query engines before defender solves. Keep the
   cached policy rows, model weights, public beliefs and scoring streams.
3. Synchronize CUDA work before explicitly releasing completed graph objects.
4. Reuse a warm-up stream per thread/device. Stress testing exposed about
   32 MiB of retained library workspace per newly used warm-up stream; repeated
   engine creation now stays stable instead of accumulating those workspaces.
5. Always enable native Python traceback logging. Permit one fresh-process
   restart for SIGSEGV/SIGABRT per queue phase. Do not retry Python OOM/assertion
   errors, skip failed trajectories, or change the policy recipe automatically.

Validation:

- **25 CPU/CUDA tests passed**, with no skipped tests. Selected policy tensors,
  belief weights, hand support and regenerated attacker query results match
  exactly. Resume and bounded-retry behavior are also checked.
- The saved attacker game `GSG_SHORT_p1_0010` reproduces its action sequence,
  score and control-variate corrections to the checked tolerance of 1e-12.
- The previously failing hybrid position passes with the preceding attacker
  query included, both fresh and cached graph updates exercised, and all hand
  and update settings retained. Peak PyTorch reserved memory is **20.90 GiB**
  for the final five-update probe. The preserved old evaluator still occupies
  its separate 6.12 GiB; it was not terminated or changed.
- A final **32-cycle native-debugger stress test** exits normally, with stable
  retained allocation after warm-up. An earlier 48-cycle reuse test also passed.
  This is evidence for the lifetime fix, not proof of the original SIGSEGV's cause.

The original source receipt was archived before updating only the two reviewed
runtime file hashes. Recipe, model hash, seeds, opening and completed scores
were retained. Evidence, source backups and test logs live under
`artifacts/pbs_repair_20261120/runtime_fix`; the compact release record is
[available locally](../../data/pbs_repair_runtime_fix_20261120.json).

Coordinator203973 / child203974 resumed at13:41:54 UTC and is advancing the
previously failing `H152_p1_0010` trajectory. The evaluation order and limits
are unchanged. No artifact deletion or VM lifecycle changes were made.

<!-- repair-review -->

## Matched-root findings

Six predeclared attacked handoffs: two compression stress cases plus four randomly selected other handoffs. This is a diagnostic set, not an estimate of ordinary game frequency. The opening, public histories and carried beliefs are fixed.

Across this set, actual CALL value is **96.98%**, the carried-belief estimate is **30.21%**, and the original local solve calls **18.63%** of the time. These are different quantities.

![Handoff beliefs and matched local action changes](../../figures/pbs_repair_20261120.png)

| Change from the original local solve | Largest absolute CALL-probability change across six roots |
|---|---:|
| More updates (2,048) | 0.365 pp |
| A011 leaves + CFR-AVG (2,048) | 1.110 pp |
| All hands retained (512) | 0.030 pp |
| 10% opponent-belief mixture | 44.049 pp |
| 50% opponent-belief mixture | 86.345 pp |

### Interpretation and next test

- More local iterations, replacing leaf values and retaining opponent hands do not by themselves repair the tested inherited decisions. Keeping a hand represented is different from assigning it meaningful belief weight.
- The belief-mixture sensitivity uses only the carried opponent factor and a uniform factor. It never sees the scoring posterior. It is an exploratory model perturbation, not a safety guarantee or an adopted production policy.
- This does not establish that leaf learning or compression never matters. The fixed-handoff comparison cannot test how a different opening changes the beliefs that arrive there.
- Test one complete rebuilt policy: frozen A011 learned values, modified CFR-AVG, full four-ply blocks with staged GSG expansion, and stronger iteration budgets. Its opening is recomputed. No target-policy exploitation training is performed.
- Compare both seats against the previous cheap GSG attacker, a fresh prefix-exact/cheap-suffix attacker constructed from the new opening mean, and hybrid152k. Passing these attacks would not certify a low full-D1 gap.

### Queue and reproducibility

Candidate: `learned_gsg_o4096_m2048_v2`; 4,096 opening updates, 2,048 middle updates, 512 from latest-claim index48; refresh4, inference chunk16,384, original10^-4 compression, terminal solves with at most12 remaining claims. Growth uses three32-update selection passes and up to one additional base-tree edge budget.

Generate64 independent prefixes per seat/opponent during the shared opening. Score16 first, then run A011 confirmation, then extend the candidate to32. A further64-score extension is queued only if neither restricted attack has a P1 upper interval below40%. This is a compute-allocation screen, not a significance test; the intervals measure sampling noise only.
The opening saves a losslessly compressed rolling solver checkpoint every512 updates, including both alternating half-step averages and previous CFR-AVG values. Resumption is checked against uninterrupted solving. Neural residual caches are regenerated on the next scheduled fresh update; no approximate tensor precision is used. If scratch space cannot hold a new checkpoint safely, it retains the previous checkpoint and all completed prefixes and logs the deferral.

A011 confirmation uses56 untouched scoring prefixes, indices8–63, all eight independent construction belief states and canonical search budgets in batches of8. The actual defender remains unchanged and uses its canonical deployed path. Early indices0–7 had already advanced under the old evaluator and are excluded. The previously reported32-game result used untouched prefixes and is unaffected. Opening/reply controls retain fixed coefficient1.

The12 initial correctness tests passed, followed by the complete six-match workflow smoke (both seats against all three opponents). Two further CPU/CUDA tests verify that memory-bounded branch selection produces identical scores and restores solver state exactly. The new adapter is checked against the original HALF0 solver and the independent CFR-AVG engine, with zero-prior hand support, lossless cached residuals and compressed-prefix/RNG checks. Shared-opening routing arrays are reused; leaf rows are grouped by claim to reduce small GPU operations. Published frozen agents are unchanged.

The full-size opening initially exceeded available GPU memory while the preserved paused evaluator retained6.12GiB. The fix releases temporary averaged policies before inference, chunks the CFR-AVG correction, and keeps exact learned residual caches in pinned CPU memory for the shared opening. The16,384-row inference batch was selected for memory headroom:32,768 was slightly faster but used more memory;65,536 failed the memory gate. These changes preserve tensor precision and solver arithmetic.

The first production launch subsequently hit a separate memory peak during deviation-based branch selection, before the final opening solve or any scoring. The correction releases unused backup tensors and temporarily moves the unused second-half average/previous-value arrays to CPU during shared-opening branch selection, restoring them bit for bit afterward. The full-size gate was extended to include this operation. The failed launch receipt is retained separately; the replacement candidate has a new source receipt.

Original own-D1 process82989 remains SIGSTOP with its live state retained. No artifact deletion, instance shutdown or learning restart is part of this queue. Artifacts: `artifacts/pbs_repair_20261120`. Dashboard: `http://localhost:18810`.

Opening timing gate, chunk16,384: 4 steady updates in 5.85s; peak allocated GPU memory 23.02GiB (this process only).

Opening timing gate, chunk32,768: 4 steady updates in 5.56s; peak allocated GPU memory 23.76GiB (this process only).

Opening timing gate, chunk8,192: 8 steady updates in 13.19s; peak allocated GPU memory 22.74GiB (this process only).

Claim grouping: 15.78s → 13.19s for the same 8-update gate (1.20×). This is a short full-size timing, not an end-to-end campaign speedup.

<!-- live-repair -->

## Live matched-root results

Root action diagnostics on saved attacked handoffs. These are **not whole-game win rates**.
The one-response column assumes the opponent calls every new raise; it is a local diagnostic only.

| Arm | Roots | Mean CALL probability | One-response diagnostic | Seconds/root |
|---|---:|---:|---:|---:|
| neural2048 | 6 | 18.55% | 21.15% | 154.0 |
| half_floor50 | 6 | 73.31% | 74.73% | 28.6 |
| full512 | 6 | 18.62% | 21.08% | 37.2 |
| half_floor10 | 6 | 34.30% | 36.29% | 28.6 |
| half512 | 6 | 18.63% | 21.09% | 21.9 |
| half2048 | 6 | 18.55% | 21.15% | 81.6 |
| half_avg512 | 6 | 18.70% | 21.58% | 24.6 |
| neural512 | 6 | 18.64% | 21.10% | 40.8 |
| neural_avg512 | 6 | 18.66% | 21.19% | 43.7 |
| neural_avg2048 | 6 | 18.43% | 21.15% | 165.7 |
| protect512 | 6 | 18.63% | 21.10% | 28.7 |
























































































































































<!-- campaign-results -->

## Complete-policy evaluation

Complete rebuilt policy. Short-model attackers are legal restricted attacks, not full own-D1. H152 is a fixed-opponent match.

| Policy / opponent / seat | Trajectories | Defender wins [95% CI] |
|---|---:|---:|
| learned_gsg_o4096_m2048_v2 / H152 / P1 | 30 | 49.91% [48.67, 51.16] |
| learned_gsg_o4096_m2048_v2 / GSG_SHORT / P1 | 30 | 66.22% [55.18, 77.27] |
| learned_gsg_o4096_m2048_v2 / GSG_SHORT / P2 | 30 | 49.51% [48.12, 50.90] |
| learned_gsg_o4096_m2048_v2 / H152 / P2 | 29 | 48.99% [47.80, 50.18] |
| learned_gsg_o4096_m2048_v2 / FRESH_SHORT / P1 | 16 | 46.32% [40.56, 52.09] |
| learned_gsg_o4096_m2048_v2 / FRESH_SHORT / P2 | 16 | 47.86% [46.23, 49.49] |

## Paused for SoG-inspired implementation

2026-11-20 23:51 UTC: worker completed its current game and exited on PAUSE. Coordinator remains suspended. All scores, prefixes and opening checkpoints retained. No new attack work queued.

| Opponent / seat | Trajectories | Defender win rate [95% CI] |
|---|---:|---:|
| learned_gsg_o4096_m2048_v2 / H152 / P1 | 30 | 49.914% [48.673, 51.156] |
| learned_gsg_o4096_m2048_v2 / GSG_SHORT / P1 | 30 | 66.224% [55.179, 77.269] |
| learned_gsg_o4096_m2048_v2 / GSG_SHORT / P2 | 30 | 49.506% [48.115, 50.896] |
| learned_gsg_o4096_m2048_v2 / H152 / P2 | 29 | 48.989% [47.798, 50.180] |
| learned_gsg_o4096_m2048_v2 / FRESH_SHORT / P1 | 16 | 46.322% [40.558, 52.086] |
| learned_gsg_o4096_m2048_v2 / FRESH_SHORT / P2 | 16 | 47.861% [46.232, 49.491] |
