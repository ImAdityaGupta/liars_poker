# 69 claims: choosing how to spend training compute

**Status: Experiment 1 training complete, 13 October 2026.** All three arms
reached 60 additional minutes; L1 and L3 continued to 120. Training ran
sequentially on instance `55757575`; continuous match evaluation and one
dashboard run on instance `55757521`.
Use each result to choose the next comparison. The aim is to find
recipes worth a long run, with inexpensive evaluation to reject clear failures
early.

## Why these three experiments

The [full/2/2 overnight run](2026-10-13_03-41-46_69_claim_sparse_q_adaptive_overnight.md)
completed 36,515 iterations in 423 measured training minutes. Late iterations
took about 0.86 seconds: 0.67 traversal and 0.19 network fitting. Both regret
learning rates reached `1e-5` within roughly two minutes. Its O4 average improved
against the June reference from a 41.57% win rate at 30 minutes to 45.91% at
420 minutes, with little change after 240 minutes.

We need to distinguish three choices: a useful regret learning rate, how to
divide traversal work between independent roots and wider expansion, and how
much data to collect before changing the policy. Edges measure work, but two
allocations of the same number of edges need not produce equally good updates.

| Order | Experiment | Main decision |
| --- | --- | --- |
| 1 | Fixed regret learning rates | Which rate lets the sparse recipe keep improving? |
| 2 | Roots versus expansion | At similar traversal work per update, should we cover more deals or more actions within each deal? |
| 3 | Data per update and fitting effort | Should we make many small updates or fewer updates from larger batches? |

All three use the 69-claim game directly. Historical 30-claim results motivate
the choices; they cannot determine the allocation that works at 69 claims.

## Cheap evaluation and early rejection

### Freeze a small opponent panel

Use both seats, with equal weight, against each of these saved policies:

| Role | Saved policy |
| --- | --- |
| Development opponent J | `artifacts/cfr_plus_69_claim_overnight/r6_s4_h4_hp2ptfhq_ss___20260626-025517/policy_snapshots/0240m` |
| Development opponent S | `artifacts/cfr_plus_69_sparse_adaptive/20261013-024345/snapshots/0420m/average_policy` |
| Held-out opponent H | `artifacts/cfr_plus_69_claim_overnight/r6_s4_h4_hp2ptfhq_ss___20260626-025517/policy_snapshots/0060m` |

The development score is the mean win probability against J and S. Always
show the two individual results and both seats as well. They represent two
training recipes; H adds a different point in the June trajectory, though
these three opponents are still a narrow test population. Freeze this panel
throughout screening. Do not train best responses to it or feed its games
into training replay.

Evaluate O4 averages at 10, 20, 30, 45 and 60 **additional measured training
minutes** after each fork, then every 30 minutes for survivors. Save online
averages and current policies too, but use O4 consistently for promotion.
Score the common source policy once so each fork has a visible starting point.
Check H only for finalists; keep some new evaluation random seeds for
confirmation.

The previous 69-claim runner fitted O4 synchronously on the training GPU:
its first five snapshot events paused training for about 168–182 wall seconds
each. Ten-minute O4 checks therefore add roughly three wall minutes per look;
five checks through 60 measured minutes add about 14–15 wall minutes per arm.
Training time and wall time must both appear on the dashboard. Moving O4 to
the evaluation machine would require transferring its frozen, much larger
replay input, whereas evaluating a completed neural policy transfers about
9 MB. First pilot this cadence on one trainer before deciding how many GPUs
to rent concurrently.

The existing `scripts/play_policies_head_to_head.py` enumerates all 14,160
legal starting-hand pairs with exact deal weights, plays both seatings, and
analytically accounts for the CALL branch while sampling continuing claims.
This integrates call-action randomness in evaluation; it is separate from
the trainer's hidden-hand call averaging. A recent 20-replicate match took
148 seconds on the laptop, excluding game-table setup. Two opponents should
therefore be a practical CPU evaluation job, but measure VM cost before
promising a cadence. Cache the game tables across jobs.

Use 10 independent weighted replicates per seating at the 10- and 20-minute
looks; use 20 at 30 minutes and later, increasing to 40 or 80 only when a
decision is close. Save each replicate's score, rather
than just the current script's summary CI. Share random inputs across arms,
keyed by replicate, seating, hand pair and decision, to support paired score
differences. Form the complete weighted score before estimating uncertainty;
the 14,160 hand pairs are not interchangeable Bernoulli trials. Use a
Student-t interval across replicate-level paired differences. Archive raw
scores and seeds so additional matches can extend a result.

### Promotion rules

- At 10 minutes, check that the evaluator works and flag large policy gaps.
  At 20 minutes, provisionally rank arms. Do not reject a finite run solely
  for weak early play.
- At 30 minutes, pause an arm only if it trails the same rival by at least
  two percentage points at both 20 and 30 minutes on both opponents, and
  fresh evaluation seeds support that gap. Otherwise keep it to 60 minutes.
- At 60 minutes, stop a clearly dominated arm if its development score was
  at least one percentage point behind at both 30 and 60 minutes, the paired
  95% interval at 60 minutes lies entirely below a one-point deficit, and
  neither opponent shows a compensating advantage of at least one point.
  Confirm a proposed rejection using fresh evaluation seeds.
- Continue the leader and an unresolved challenger to 120 minutes. If all
  arms overlap, retain the cheaper arm and the most informative alternative;
  do not turn an unresolved screen into a claimed winner.
- Confirm promising choices against H, in a match between finalists, and
  with a second training seed before a major overnight commitment. Follow
  with matched-budget depth-2 BR on selected policies. New random match seeds
  measure evaluation uncertainty; they do not replace a second training seed.

The one-point margin is a practical screening choice. Repeated looks,
selection of a leader and one-seed training make these rejection rules
heuristics, not a formal guarantee that a discarded arm cannot win later.
Preserve its latest checkpoint. Head-to-head strength can be nontransitive:
a higher panel score is evidence to continue investigating, not an
exploitability estimate. A finalist that improves only against J needs
particular scrutiny.

## Common recipe and accounting

Use cumulative conditional aggregate-then-clip neural CFR+, plain MSE,
2048x2048 regret networks, 1024x1024 strategy networks, Q256 with recursive
opponent correction, and one sampled opponent reply. Always evaluate CALL.
The first own decision expands all legal claims; later budgets refer to
claims only. Guarantee the highest-regret claim and draw remaining claims
uniformly without replacement with their correct inclusion probabilities.
The risk network is omitted from these initial comparisons.

**Verified label correction, 14 October:** experiment 1 actually used
full/2/2/... at own decisions. The deployed runner has schedule `[4, 2]`;
the GPU implementation indexes it by absolute own-decision number, so its
index-zero value is overridden by full first expansion. The second decision
uses index one, namely 2, and the last entry repeats. Both deployed file hashes
match the laptop. L1/L3/L10 names still identify learning rates and all results
remain valid, but descriptions of them as full/4/2 were wrong. Original
manifests and checkpoints are preserved unchanged. The separate 30-claim
sparse-selector manifest uses `[30, 4, 2]` and really does mean full/4/2.

Keep 24 regret and six online strategy fitting steps, regret batch 4096,
8M-row per-player buffers, and the existing warm O4 refit of 5,000 steps at
batch 16,384, except where experiment 3 explicitly changes fitting effort.
Keep Q fitting at 200 steps every five measured training minutes after its
initial readiness fit. Record Q training, inference, readiness and sample
counts; changing traversal changes Q's data as well as regret data.

Use the existing nominal K ramp, 1,024 to 4,096 over 20,000 outer iterations,
for experiments 1 and 2. The actual player roots are approximately 0.6K and
2.4K, so total roots are approximately 3K. Checkpoint manifests must record
actual roots, including rounding and safety caps. Fork weights, optimizers,
replay, Q and random-generator state together. Shared initialization helps
comparison but does not create independent training-seed replication.

The primary economic axis is elapsed allocated GPU time, including Q fits,
O4 work if it occupies that GPU, serialization and idle waits. Also show
measured training minutes, cumulative roots, sampled own-claim edges and
iterations. Count opponent work and baseline inference separately. The
available-edge count at visited nodes is not the work of the full tree.

Run policy evaluation on separate CPU workers. O4 needs an immutable replay
snapshot; measure its overhead and keep its queue bounded. Archive every
small policy snapshot, logs and evaluation results. Retain a rolling trainer
checkpoint, common fork sources and shortlisted endpoints. Pilot checkpoint
and replay sizes before launching concurrent workers; never silently discard
regret rows to meet a purported matched-data budget.

## Experiment 1: remove the LR collapse

**Question:** can the current sparse recipe improve substantially with a
regret learning rate that stays usable?

Create a fresh shared five-minute prefix with full/2/2 expansion, seed 17 and
regret LR `3e-4`. Fork three constant-rate continuations:

| Arm | Regret LR after the prefix | Reason to include it |
| --- | ---: | --- |
| L1 | `1e-4` | Conservative rate motivated by the successful 30-claim continuation |
| L3 | `3e-4` | Intermediate rate; avoids both extremes |
| L10 | `1e-3` | Tests whether substantially larger updates are useful in this early sparse regime |

The old adaptive run supplies historical context only. The new arms share
the same prefix and have no LR controller. The short prefix is a practical
way to avoid confounding each continuation with a different initialization;
it does not establish the best LR from iteration zero.

Screen at 10/20/30/45/60 minutes, extend at most two arms to 120. Log pre/post-fit
error and movement, output scale and correction tails to explain outcomes;
promote using policy results. If every fixed-rate arm stalls, LR collapse
was not sufficient to explain the failure. If only high rates deteriorate,
retain the stable lower rate for the next experiment. If rates are tied,
prefer `1e-4` provisionally. Confirm the chosen full recipe from scratch later.

## Experiment 2: wider expansion with a maintained edge target

**Launched 14 October.** The subsequent agreement supersedes the constant-K
draft below: four arms start from scratch, keep regret LR at `1e-4`, and
adjust their own root counts toward 10M sampled own-claim edges per iteration.
They rotate every 15 measured minutes to **120 minutes each**, not 60.
The complete current protocol, guards and operational status are in
[maintained-edge expansion](2026-10-14_01-15-34_69_claim_edge_matched_expansion.md).

### Earlier constant-K draft (superseded)

**Revised 14 October; main training not launched.** Start each arm from
scratch, with the same initialization seed and fixed regret LR `1e-4`.
Use the same constant actual root counts for every arm, not a K ramp or
per-arm multiplier. This isolates expansion more directly. Wider arms spend
more edges per update, so compare time, cumulative edges and iterations;
the experiment is not matched in edges per iteration.

| Candidate | Effective own decisions | Stored cap sequence |
| --- | --- | --- |
| Historical reference | full, 2, 2, 2... | `[69, 2]` (historical `[4, 2]` has the same effect) |
| E42 | full, 4, 2, 2... | `[69, 4, 2]` |
| E82 | full, 8, 2, 2... | `[69, 8, 2]` |
| E43 | full, 4, 3, 3... | `[69, 4, 3]` |
| Wider pilot | full, 20, 10, 2, 2... | `[69, 20, 10, 2]` |

CALL is always exact and additional to these claim budgets. Cap by the number
of remaining legal claims. The first decision is each player's first own
decision, not necessarily the opening move of the game.

Before selecting K and the training arms, measure short initial-network and
L1-final-policy workloads on the idle 5090, including the wider candidate.
Keep network sizes, recursive Q behaviour, sampler, 24/6 fitting steps and
record insertion consistent with production. Test nominal K=2048, 4096 and
8192 if small-root measurements fit safely. Record actual counts explicitly:
K=4096 means 2432/9856 roots by seat; K=8192 means 4928/19648 under current
rounding. Nominal K is not roots per player. Check regret capacity and do
not silently lower K during the later fixed-K learning experiment.

Rotate the selected arms in 15-measured-minute blocks, saving their complete
states and O4 policies before switching. Initially target 60 minutes per arm.
Checkpoint load/save and O4 time are excluded from measured training minutes
but included in reported wall time. Preserve RNG, replay and optimizer state
on every switch. The short pilot does not launch these learning runs.

Historical L1 curves are context, not a matched from-scratch control: they
used a different expansion schedule, a five-minute shared prefix and a root
ramp. Choose the final arms and K from measured feasibility, not the names
of the old runs. Timing details and results are in
[the expansion profile](2026-10-14_00-15-01_69_claim_expansion_profile.md).

## Experiment 3: fewer updates from larger batches

**Question:** after choosing where to expand, are we changing the policy too
often for the amount of data and fitting in each update?

Fork the selected experiment-2 checkpoint. Freeze its actual roots per update
at K0 for this screen; keep expansion and LR fixed. Here K0 denotes the full
two-player root allocation, not the nominal schedule parameter.

| Arm | Roots/update | Regret steps | Online strategy steps |
| --- | ---: | ---: | ---: |
| U1 | K0 | 24 | 6 |
| U4 | 4 K0 | 24 | 6 |
| U4-fit | 4 K0 | 96 | 24 |

U4 buys better sampled targets but less fitting per traversed root. U4-fit
approximately restores U1's fitting steps per root, while changing the
policy less often. Together they distinguish whether larger batches help
and whether fitting limits their benefit. Compare at equal cumulative edges
and rental time, as well as the usual time-based snapshots.

Collect each player's larger batch under its frozen traversal policy,
aggregate the whole batch before clipping once, then fit. Preserve alternating
player updates. Microbatching must not become four hidden CFR iterations.
Do not multiply the mean increment by four or introduce `/t`. Verify that
the larger batch fits the regret replay budget; if not, use a common factor
of two for both larger-batch arms or implement lossless aggregation first.

Keep linear averaging by outer iteration. Fewer updates therefore also
change cumulative-regret growth and the relative weight of the inherited
average. This is a test of complete recipes, not a pure variance measurement.
Report those differences rather than silently rescaling regret or average
weights. Use the same early screening and continuation scheme.

If U4 wins, larger batches can pay despite less fitting. If only U4-fit wins,
data and fitting should increase together. If U1 wins, frequent updates are
valuable at this stage. If none improve, stop expanding this grid: the next
question is whether Q or the sampled-and-clipped regret target needs a
different estimator. Selective call averaging is a candidate then, with its
own cost and variance test.

## Work required before launching

The current 69-claim runner and match evaluator provide most of the pieces.
Experiment 1 now has fixed-LR forks from a complete trainer checkpoint,
the planned early O4 schedule, immutable policy publication, a continuous
replicate-level match evaluator and a single dashboard. The evaluator gives
required replicates to new snapshots first, then extends the newest snapshots,
then raises the minimum replicate count across all older snapshots without a
fixed upper limit. It finishes the current small batch before reprioritising.
An explicit `PAUSE_EVALUATOR` file stops it gracefully; otherwise it keeps
evaluating even after the initial targets are met. Results survive evaluator
restarts, and incomplete batches can be retried without duplicating saved
replicates. The dashboard shows per-opponent and paired arm comparisons, queue
activity and trainer progress without reloading the whole page.

Experiment 2 still needs per-arm root multipliers, and Experiment 3 still
needs the larger-batch settings and aggregation validation. Match scores use
a linear probability axis; any BR exploitability plots use a log axis where
the values and intervals permit it.

Start with one 5090 trainer and one CPU evaluation VM. Benchmark one
10-replicate and one 20-replicate match on the evaluator with four Torch CPU
threads, then two matches in parallel. A 16-effective-core CPU, at least
32 GB RAM and modest disk is a starting point, not a performance guarantee:
the actual machine must finish both development opponents before the next
10-minute snapshot arrives. Cache J, S and the game tables on that machine.
Transfer only ready neural policy directories, a few megabytes each; trainer
checkpoints and O4 replay inputs stay on the GPU VM. Queue evaluations by
snapshot with the newest ready snapshot first, save every individual match
result, and resume incomplete batches after a restart. Add trainer and
evaluator health, running prices, snapshot age, queue depth, completed
replicates, and O4/GPU time to one dashboard. If the pilot stays ahead of
the queue, rent another two comparable trainers for the remaining LR arms;
scale evaluator workers only if their measured queue grows.

The current dashboard reports trainer and evaluator heartbeats, per-arm
training and O4 time, opponent scores with intervals and paired differences.
Live rental prices and total GPU usage require machine-side metadata at
deployment; do not infer either from measured trainer minutes.

### Experiment 1 launch layout

On the evaluator VM, install the same code and CPU PyTorch environment and
copy the three fixed opponent policies once. Use
`scripts/start_cfr_plus_69_lr_evaluator.sh EVAL_ROOT J_POLICY S_POLICY H_POLICY`
to start the match queue and dashboard in separate tmux sessions. The
dashboard listens on the evaluator's localhost port 18782. On the laptop,
run `scripts/tunnel_cfr_plus_69_lr_screen.ps1 -SshHost HOST -SshPort PORT`.
The evaluator instance has an on-start hook that relaunches the queue and
dashboard after a host restart; saved replicate rows are recovered automatically.

On a trainer VM, run `scripts/launch_cfr_plus_69_lr_screen.sh RUN_ROOT prefix`
to create the common five-minute checkpoint and its O4 baseline policy.
Then run `scripts/launch_cfr_plus_69_lr_screen.sh RUN_ROOT L1|L3|L10
PREFIX_RUN [STOP_TOTAL_MINUTES]` for each fork. The default stop is 65 total
measured minutes: five prefix minutes plus 60 arm minutes. The arm's labels
`0010m`, `0020m`, etc. denote *additional* minutes. Rerunning the same arm
resumes its rolling checkpoint; raising the total target extends it.

Each trainer runs `scripts/publish_cfr_plus_69_eval.sh TRAIN_RUN ARM
EVAL_HOST EVAL_PORT DEDICATED_KEY EVAL_ROOT` separately. It copies only
finished O4 neural policies and the small training status JSON, installs
each snapshot atomically and retries after an SSH interruption. Give the
trainer a dedicated VM-to-VM SSH key; do not copy the laptop's private key.
The evaluator discovers completed policies without restarting. The current
trainer run root is `artifacts/cfr69_lr_screen_20261013`; the one-command
orchestrator is `scripts/start_cfr_plus_69_lr_screen.sh`. Its prefix and three
forks run sequentially on one 5090, with separate publisher sessions. To view
the dashboard on the laptop, open `http://127.0.0.1:18782/` while the SSH
tunnel is active; restart the tunnel with
`scripts/tunnel_cfr_plus_69_lr_screen.ps1 -SshHost HOST -SshPort PORT` using
the **current direct** evaluator endpoint from `vastai ssh-url 55757521`.
To request
held-out H matches for a finalist, create
`EVAL_ROOT/heldout/ARM/SNAPSHOT_LABEL`; the queue picks it up. The publisher
can also publish the common prefix as arm `prefix`.

Local fork/schedule/queue/dashboard tests passed. On the rented VMs, a real
one-replicate match and a one-root GPU iteration passed; the dashboard returned
HTTP 200 through the local tunnel, and the dedicated VM-to-VM SSH connection
worked after attaching its public key through Vast. The full-size traversal,
first O4 refit and policy publication still need live confirmation.

Budget and launch one experiment at a time. Three arms to 60 additional
training minutes cost three measured GPU-training hours, plus the common
prefix. At the previous O4 speed, five refits per arm add roughly another
42–45 GPU wall minutes across the three arms; Q fitting and other overhead
add more. Extending two arms to 120 costs another two measured training hours
and four additional refits. If the three arms run on separate 5090s, the
calendar time can shrink while total GPU-hours stay similar. Measure the first
pilot's snapshot and evaluation costs before renting multiple trainers.

## Results

Results read after both continuations completed on 13 October. Times below
exclude the shared five-minute prefix. Each 60-minute panel score has 436
matched J/S replicates. At 120 minutes L1 has 370 and L3 has 96; the evaluator
continues adding replicates. Confidence intervals describe match uncertainty,
not variation between training seeds.

| Arm | Additional training | CFR+ iteration | Win rate vs J | Win rate vs S | Mean panel score |
| --- | ---: | ---: | ---: | ---: | ---: |
| L1, `1e-4` | 60m | 8,853 | 45.83% | 51.16% | 48.49% |
| L3, `3e-4` | 60m | 8,183 | 44.90% | 49.51% | 47.21% |
| L10, `1e-3` | 60m | 8,298 | 44.73% | 49.13% | 46.93% |
| L1, `1e-4` | 90m | 12,080 | 46.47% | 52.42% | 49.45% |
| L3, `3e-4` | 90m | 11,165 | 45.71% | 50.61% | 48.16% |
| L1, `1e-4` | 120m | 14,884 | 46.89% | 53.06% | 49.98% |
| L3, `3e-4` | 120m | 13,828 | 46.25% | 51.44% | 48.85% |

![Fixed LR comparisons by training time and iteration](../../figures/cfr69_lr_screen_results.png)

The upper row compares measured training time, excluding O4 refits; the lower
row compares outer iterations. Crosses mark actual snapshots and error bars
show 95% match intervals, often smaller than the markers. The dashed line is
50% against each opponent, not a Nash or exploitability threshold. L10 ends
at 60 minutes because it was not selected for continuation.

L1 leads on both opponents at 60 and 120 minutes. Its paired panel advantage
over L3 is 1.287 percentage points [1.266, 1.309] at 60 minutes and 1.104
points [1.062, 1.145] at 120, using 96 common replicate IDs for the latter.
The lead is real for these trained policies and this panel, rather than a
Monte Carlo fluctuation. L1 also leads over the overlapping iteration range;
there is no exactly matched-iteration evaluation, so do not assign a precise
per-iteration advantage by interpolating the curves.

Both continuations keep improving. From 60 to 120 minutes, L1's panel score
rises from 48.49% to 49.98%, and L3's from 47.21% to 48.85%. L1 gains about
0.96 points during 60-90m and 0.53 during 90-120m: progress slows but does not
stop. Its last 15-minute step adds about 0.21 points. L3 gains about 0.35
points in its last step. There is no late reversal in these sampled snapshots.
L1 beats S but still loses to J; its almost-50% panel mean hides that difference.
Panel strength is not exploitability, and the two opponents are a narrow test.

The time comparison also includes throughput differences: L1 completes more
iterations than L3 in the same hour. It sampled about 3.64 billion own-claim
edges after the prefix, versus 3.75 billion for L3 and 3.87 billion for L10.
Its lead is therefore not explained by having sampled more own-claim edges,
although independent roots and the number of policy updates also differ.

At 120 minutes L1 has sampled 8.286 billion own-claim edges after the prefix,
versus 8.433 billion for L3. L1 has generated about 95.0 million roots across
both seats, versus 84.8 million for L3. It has more policy updates and
independent roots, but slightly fewer own-claim edges. This is a comparison
of complete recipes with evolving trajectories, not identical training data.
Recorded cumulative O4 fitting costs are 23.4 minutes for L1 and 22.6 for L3;
these are additional to measured training time, and are not total rental time.

### Takeaways and next decision

- Use fixed `1e-4` as the working LR for the next sparse-expansion comparison.
  It is the strongest tested choice here; the result does not prove that
  `1e-4` is universally optimal or that adaptive LR cannot work.
- Aggressive own expansion can still learn at 69 claims when LR is held
  usable. Continued improvement is encouraging, but this run has not yet
  overtaken J or demonstrated low exploitability.
- The extension does not establish a plateau. Its slower gains justify a
  compute-allocation comparison, not the claim that more training is useless.
- Next compare roots versus expansion from fresh initializations, rather than
  enlarging the LR grid or inheriting L1's trained Q and average. Confirm a promising recipe on held-out H and another
  training seed before treating the panel ranking as a general result.

Compact results and replicate counts are retained in
[the dashboard export](../../data/cfr69_lr_screen_results_20261013.json).
Regenerate the figure with `scripts/plot_cfr_plus_69_lr_and_value_results.py`.
No further training was launched for this analysis; the match queue remains active.

J's saved June evaluation used a GPU action-conditioned fitted-return best
responder, with five measured training minutes shared across both seats. It
found win probabilities 0.59469 and 0.59697, giving discovered exploitability
0.19166. Five snapshots were screened in 28.14 wall minutes altogether, about
5.6 minutes per snapshot on that GPU. The estimate was still increasing during
the last training minute; it is evidence of exploitable behavior, not an exact
best-response value. The responder policy and its logs are retained under
`artifacts/cfr_plus_69_claim_overnight/r6_s4_h4_hp2ptfhq_ss___20260626-025517/approx_br_hourly_5m/snapshot_0240m`.

### Post-screen continuation queue

After L10 reaches its 60-minute fork endpoint, the evaluator waits until each
arm has a ready `0060m` O4 policy and at least 20 shared replicate IDs against
both J and S. It ranks arms by the mean paired panel score
`mean((J_rep + S_rep)/2)` and selects the top two. A trainer-side queue then
resumes those arms from their rolling checkpoints, one at a time, to 120
additional measured minutes (125 minutes including the shared prefix). It
retains the existing constant LR, K ramp, expansion and fitting settings.
The continuations now produce an O4 policy every 15 additional measured training
minutes, fitted synchronously on the 5090. Only the small completed policy is
sent to the evaluator for matches. Remote O4 fitting was rejected because each
full frozen input contains 10.46 GB of replay tensors: sending it every five
minutes would cost approximately $3.84/hour at these rentals' bandwidth rates,
before compression. No full replay transfer or evaluator-GPU fitting was launched.
The continuations resume their own checkpoints. New snapshots are
published to the same evaluator and appear on the same dashboard. The dashboard
shows the selected arms, their 60-minute panel scores, and continuation status.

This is a screening rule, not a formal promotion test: it guarantees a direct
longer look at the two strongest observed policies, while the one-seed results
and fixed opponent panel still limit generalization.
