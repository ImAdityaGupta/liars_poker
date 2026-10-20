# Training work: roots, edges, updates, fitting and averaging

Written 14 October 2026. This is a framework for interpreting our experiments,
not a claim that we have found the optimal allocation. No new training was run
for this note. Eight new figures below use logarithmic axes on both dimensions.
They are built from newly derived snapshot-to-snapshot work measurements,
not just reformatted copies of the old time plots.

**Updated after pausing the E rotation on 14 October:** all four E arms have
completed 60-minute O4 policies and depth-one evaluations. E42 had already
entered the next block and was paused at **73.42 minutes, iteration 1,352**;
its extra progress is preserved in its rolling checkpoint. Quality/allocation
snapshot plots stop at the common 60-minute horizon. Per-iteration plots retain
E42's additional logged work. All four resumable checkpoints remain on the VM;
the evaluator and publisher remain running. No instances were stopped.

## 1. The useful units

A **root** is one sampled starting deal for one traversing player's update.
It can generate a whole tree: we expand selected own actions, sample opponent
replies, and continue until calls terminate the branches. A root is not one
regret row, one action or one completed game.

An **own-claim edge** is a raising claim whose child continuation we actually
traverse at an own decision. The current counters exclude CALL and opponent
replies. An unexpanded action supplied by Q is not an expanded claim edge,
although its estimate can still affect the regret target.

A complete **iteration** updates both players, alternately. It includes two
traversals and their fitting; it is not one sampled game. Check this definition
before comparing older implementations.

| Quantity | What it describes | What it does not describe |
| --- | --- | --- |
| Roots per iteration, separately by player | Number of sampled deals before changing each policy | Tree breadth, generated rows, or fitting quality |
| Own-claim edges per root | Observed exploration within each deal | Where exploration occurs or the quality of the resulting estimates |
| Own-claim edges per iteration | Traversal data/work before the next complete update | Equal GPU cost or equal neural fitting effort |
| Cumulative roots and edges | Total deals and expanded own claims consumed so far | How they were distributed between updates |
| Regret fitting steps, batch and LR | Effort spent approximating each update | Whether the sampled targets themselves are accurate |
| Averaging method, data capacity and fitting | How the played policies become the evaluated average | Quality of the underlying regret updates |

For each player in one iteration:

**edges per iteration = roots per iteration × average edges per root.**

For a whole run, divide total edges by total roots to obtain the root-weighted
average. Do not multiply unrelated time averages. Combining players is useful
for accounting, but hides their different costs and data coverage.

### Expansion schedule versus edges per root

The expansion schedule is a setting; edges per root is a measured outcome.
For example, full/20/10/2 and full/4/3 allocate breadth differently even if
they happen to generate similar totals. Available claims also decrease as
the bidding history grows. Policies that call more often or jump to higher
claims can generate smaller trees without any change to the schedule.

Record both the schedule and observed edges/root over training. Equal total
edges do not imply equal action coverage, variance or strategic information.
Sampling estimates for several branches of one deal are also correlated.

## 2. How to divide a fixed budget

There are two allocation decisions before fitting:

1. **Within an update:** spend edges on more independent roots, or broader
   exploration within each root?
2. **Between updates:** collect a larger dataset before changing the policy,
   or make more updates from smaller datasets?

Holding edges/iteration fixed while changing expansion forces a compensating
change in roots. Holding roots fixed while changing expansion does not hold
work fixed. Neither comparison alone answers both questions.

Fitting adds a third decision. Our usual 24 steps at batch 4,096 make 98,304
training-row draws per player per iteration, with replacement. This is not
98,304 distinct rows or information sets. One regret row can contain targets
for many actions, and aggregation can combine many visits. The ratio of row
draws to available rows is a diagnostic, not a sufficient measure of learning.

Larger traversal batches with unchanged fitting may improve targets without
letting the network absorb the improvement. Conversely, simply increasing
fitting can spend more compute learning noisy or systematically wrong targets.

Averaging is another axis, not a footnote. Six online strategy steps and an O4
refit are different approximations of the same played-policy trajectory.
Linear averaging weights iterations, not GPU seconds or expanded edges, so
changing the number of iterations also changes the distribution of weight
over the training phases. Fitting and reservoir capacity must be recorded.

## 3. What the 18-claim experiments tell us

### Root budgets with tabular regrets and exact averaging

[Part B of the traversal-schedule experiment](../experiments/18_claim/2026-10-01_10-25-57_18_claim_average_fit_traversal_schedule_regret_noise.md)
kept full own-action expansion and removed neural regret and averaging errors.
K here means **roots per player**, not our later nominal balanced-root K.

| Arm, after 1,140 measured minutes | Iterations | Cumulative roots/player | Exact exploitability |
| --- | ---: | ---: | ---: |
| Constant K=256 | 42,012 | 10.8M | 0.00359 |
| Constant K=1,024 | 38,646 | 39.6M | 0.00175 |
| Constant K=16,384 | 16,083 | 263.5M | 0.00076 |
| Increasing K: 512 → 7,680 → 32,768 | 22,507 | 191.7M | 0.00071 |

![18-claim table runs: exact exploitability by cumulative roots, and window roots per iteration by iteration; both panels log-log](../figures/natural_units_18_root_allocation.png)

Read the left panel together with the allocation schedules on the right.
At matched cumulative
roots, constant-K runs were generally close, roughly within 15% in the reported
windows. Larger K won at equal time partly because it amortized an expensive
exact-average update: approximately 1.4–1.8 seconds per iteration regardless
of K. The increasing schedule was modestly better per root; later decreasing
K damaged progress. These are observations supporting increasing K, not proof
that every game or neural trainer needs it.

**There was no demonstrated small-K asymptotic floor.** Even K=256 continued
improving. A sampling-noise floor is therefore a hypothesis, not something
established just by seeing a curve flatten. This study did not save comparable
claim-edge totals for the tables; roots are its available work axis.

### Neural regrets, seat allocation and averaging

![18-claim neural runs: edges per iteration, edges per root and exact quality per cumulative edge, all log-log](../figures/natural_units_18_neural.png)

**Read the three panels together.** The first shows almost identical edges
per iteration for these arms. The second shows much lower combined edges/root
for rebalanced P and O_inverse_P, because their mix contains more cheap
player-2 roots. This is not reduced action expansion: all four fully expand
own actions. The third shows that the LR/call-averaging recipe changes quality
far more than the small differences in edge budgets.

Near their final snapshots, C and P collect about 1.93M and 1.99M edges/update,
respectively, but average about 60 versus 34 edges/root. The corresponding
root counts are 32k versus 58k/update. This is a concrete example of why roots
alone mischarge work, and why combined edges/root needs a seat-allocation caveat.

The [18-claim reference comparison](claim_exact_reference_comparison.md)
contains measured edge totals for the later neural ablations. Rebalancing
roots from equal seats to approximately 0.6K/3K produced about 1.8 times as
many roots but nearly the same number of claim edges: player-2 roots were
cheaper. Comparing nominal K or combined roots alone would mischarge that work.

At 8B measured claim edges, exact exploitabilities were:

| Neural recipe | Exact exploitability of O4 average |
| --- | ---: |
| C: baseline | 0.00256 |
| P: rebalanced roots | 0.00218 |
| O_inverse: call averaging and decayed regret LR | 0.00115 |
| O_inverse_P: also rebalanced roots | 0.00106 |

These values are log-log interpolations from the reference note. They show
that edges are not interchangeable learning units: seat allocation and the
learning recipe change the result at similar traversal counts. Call averaging
also adds policy queries that claim edges do not count, so this is not an
equal-total-compute comparison.

Two other studies constrain the interpretation:

- [Offline average fitting](../experiments/18_claim/2026-09-30_21-47-00_18_claim_offline_average_fitting.md)
  and the [optimizer study](../experiments/18_claim/2026-10-01_00-58-40_18_claim_average_fit_optimizer_and_objective.md)
  showed large gains from refitting the average on a frozen reservoir. An
  apparent plateau can belong to the average representation, not traversal.
- The [24/96/384-step regret-fit continuations](../experiments/18_claim/2026-09-30_00-55-10_18_claim_regret_fit_steps_sweep.md)
  did not demonstrate a sustained gain just from more fitting. Thus fewer
  fitting steps per collected row is a plausible concern, not an established
  explanation for every bad curve.

## 4. What changes at 30 claims

The [two long-run setups](two_30_claim_neural_cfr_plus_runs.md) expose a naming
trap: the first run used K roots **for each player**; the 5090 recipe used
approximately 0.6K/2.4K. Equal nominal K meant 2K versus 3K total roots, with
different seat allocation. Both fully expanded own actions, but differed in
regret fitting batch, LR, averaging width and replay capacity.

| Run | Data allocation | Regret fitting/player/iteration | Evaluated average |
| --- | --- | --- | --- |
| First W512/W2048 comparison | Full own expansion; K/player ramped from 1,024 to 16,384 over 1,440 measured minutes | 24 steps, batch 1,024, constant LR 1e-3 | Six online steps plus O4; strategy width 512, 4M reservoir/player |
| 5090 original and LR forks | Full own expansion; same time-based nominal ramp, balanced as 0.6K/2.4K | 24 steps, batch 4,096; inverse-iteration LR, then fixed-rate forks | Six online steps plus O4; strategy width 1,024, 8M reservoir/player |
| Later capped recursive-Q family | Full/12/6 own-claim budgets; learned baselines and root schedules | Neural fitting; see each arm's manifest | O4 policies, scored by depth-two responder |

The 5090 1e-4 fork's 1,110-minute policy reached **0.01720 exact
exploitability**, versus **0.01245 discovered by depth two**. Most other
30-claim policies have only approximate scores. Evaluator strength is a
separate issue from all the training units above.

The [recursive-Q work comparison](30_claim_recursive_q_work_comparison.md)
measured the capped risk-guided run at 600 minutes:

- 76.82B expanded own-claim edges;
- about 107 expanded edges per recorded root, combining seats;
- 68.1% of the legal claim edges available at the layers actually visited.

That last fraction is **not** the cost ratio to a genuine full-expansion run:
omitted actions would create additional descendants. Historical full-run
edge totals were not logged. Its plotted 157-edges/root conversion is only an
orientation estimate, not a valid matched-edge comparison.

This evidence supports measuring roots and realized tree breadth separately.
It does not establish how much full expansion would cost or whether the
capped recipe wins at equal edges. Q inference and opponent work also explain
why reducing claim edges need not proportionally reduce iteration time.

![30-claim recursive-Q runs: depth-two quality versus measured edges and window tree breadth versus cumulative roots, both log-log](../figures/natural_units_30_recursive.png)

**Left:** improvement becomes slow after the initial decline, despite billions
more measured edges. There is no historical full-run curve here because its
edge counts are missing; the plot does not manufacture that comparison.
**Right:** the risk trajectory's later roots decrease from roughly 121 to
104 edges/root. The decision-aware fork brings that to about 90–93, without
a clear quality advantage in the left panel. These are differences between
successive snapshots, not cumulative averages that hide later changes.
The first interval of each series is omitted from the breadth panel to avoid
mixing an unlogged prefix or shared pre-fork work into that measurement.
The saved compact source does not retain scoring intervals, so this plot
cannot establish significance for the small differences between forks.

## 5. How this explains the current 69-claim comparison

The [L screen](../experiments/69_claim/2026-10-13_14-45-41_69_claim_compute_allocation_screen.md)
used full/2/2/... expansion and a small, iteration-based root ramp. The
[E experiment](../experiments/69_claim/2026-10-14_01-15-34_69_claim_edge_matched_expansion.md)
uses broader schedules and an edge-target controller. All have 24 regret-fit
steps, batch 4,096, six online strategy steps and O4 snapshots.

At approximately 15 **total** measured training minutes:

| Arm | Expansion | Iterations | Total own edges | Mean edges/iteration | Mean edges/root | Depth-one CALL score |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| L1 | full/2/2/... | 2,283 | 0.699B | 0.306M | Not recovered here | 0.451 |
| E42 | full/4/2/... | 238 | 1.397B | 5.871M | 144 | 0.695 |
| E82 | full/8/2/... | 313 | 1.574B | 5.029M | 185 | 0.648 |
| E43 | full/4/3/... | 311 | 1.423B | 4.576M | 133 | 0.615 |
| E20 | full/20/10/2/... | 331 | 0.968B | 2.924M | 453 | 0.541 |

Means are whole-trajectory averages, not the controller's latest window or
its target. L totals include the five-minute shared prefix at LR 3e-4;
E starts at LR 1e-4. E initially targeted 10M edges/iteration and later switched
to 6M; achieved budgets were substantially smaller. Source: the recovered
[L snapshot edge totals](../../artifacts/cfr69_lr_screen_20261013/snapshot_edge_totals.json)
and [saved dashboard export](../../artifacts/cfr69_lr_screen_20261013/latest_dashboard.json).
Scores are depth-one discovered exploitability, not exact exploitability.
They were rescored on 15 October with 42,800 games per seat instead of 10,000;
the figures in this section use the rescored values.

E20 explores much more within each root while collecting fewer edges between
updates than the other E arms. Its better early result is compatible with
both benefits. L uses far less traversal data per update and makes many more
updates per billion edges. Its advantage could involve update frequency,
fitting per unit data, or the different early LR; it does not isolate the
effect of narrow expansion. Four E snapshots through 60 minutes still do not
establish a long-run slope or limiting value.

### New views of the current allocation

![69-claim allocation map: window edges per root against window edges per iteration, log-log](../figures/natural_units_69_allocation.png)

**How to read this map:** right means broader realized trees; up means more
data between updates. A diagonal of constant roots/update follows
edges/update = roots/update × edges/root. Hollow circles mark first snapshots;
diamonds mark latest snapshots. Intermediate points follow chronological
snapshot order. Window lengths are the intervals between evaluated snapshots,
not the controller's 50-iteration windows.

This separates the two changes bundled into the E experiment. By E42's
60-minute snapshot, its latest window averages **94 edges/root and 5.99M
edges/update**, versus **93 and 0.89M** in L1's final evaluated window. These
are different training stages, not matched policies, but the allocation
geometry is clear: similar realized breadth, roughly 6.7 times as many edges
between updates. E20's 45–60-minute window instead averages **290 edges/root
and 6.30M edges/update**: substantially broader trees with fewer roots.
E42/E82/E43 moved left as their learned trees shrank, even though their
expansion schedules did not change. This also cautions against identifying
edges/root with the nominal action cap.

![69-claim allocation map with roots per iteration on the y-axis and edges per root on the x-axis, both logarithmic](../figures/natural_units_69_roots_allocation.png)

**Alternative coordinates: deals versus breadth.** Right still means more
expanded edges within each root; up now means more sampled roots before
updating. Both players' actual root counts are combined, not nominal K.
The descending dashed diagonals hold total edges/update constant at 1M, 6M
and 10M. Moving right along one diagonal trades independent sampled deals
for more exploration within each deal.

This is the same frozen data, not another experiment. The latest windows put
L1 at about **9.6k roots/update and 93 edges/root**, E42 at **63.9k and 94**, and
E20 at **21.7k and 290**. It makes the two allocations more explicit than the
edges/update plot: E42 chiefly samples many more deals between updates, whereas
E20 spends substantially more work within each deal. These points come from
different training stages; they are descriptions of allocation, not a causal
quality comparison. Hollow circles and diamonds have the same meaning as above.

A [subsequent frozen E20-to-E43 check](../experiments/69_claim/2026-10-14_06-15-44_69_claim_frozen_e20_to_e43.md)
held the E20 regret policies and Q fixed at iteration 677. Changing only
expansion reduced edges/root from **269 to 97** over matched deals. Thus
the larger E20 tree was largely a direct protocol effect, not a property
that its learned policy retained under the narrower traversal.
The accompanying buffer check found no overflow: the largest retained regret
dataset was 3.11M rows against an 8M capacity. The important distinction is
instead fitting coverage: fixed 24-step fits sample a smaller fraction of E's
larger datasets. Aggregated targets still use all visits, so undrawn rows are
not automatically entirely wasted.

![69-claim depth-one CALL scores against cumulative edges and iterations, both log-log with confidence intervals](../figures/natural_units_69_quality.png)

**Left:** L remains better per expanded edge over the observed overlap;
E20 is the best E recipe at its available snapshots. **Right:** the E policies
have completed far fewer updates. Most L/E evaluation ranges do not overlap
in iteration, so the separated curve segments are not evidence of which is
better at equal iteration. All four E arms have evaluations at 15, 30,
45 and 60 minutes, rescored on 15 October with 42,800 games per seat. Neither
the slope nor an eventual crossing can be established from these short series.
Error bars cover Monte Carlo scoring uncertainty, not the depth-one responder's
missed exploitability or variation across training seeds.

At the common 60-minute horizon:

| Arm | Iterations | Cumulative own-claim edges | Depth-one CALL score | 95% scoring interval |
| --- | ---: | ---: | ---: | --- |
| E42 | 1,089 | 6.492B | 0.4239 | [0.4208, 0.4269] |
| E82 | 1,269 | 7.306B | 0.4051 | [0.4021, 0.4082] |
| E43 | 1,156 | 6.503B | 0.3977 | [0.3945, 0.4009] |
| E20 | 826 | 3.606B | **0.3865** | [0.3833, 0.3897] |

E20 remains the best point estimate at equal measured training time and
uses fewer cumulative own edges, but its margin over E43 is smaller than
early in training. Cumulative budgets were not matched: E20 spent much of
its early trajectory below target. L remains stronger at overlapping edge
budgets. These observations support a breadth-versus-update-frequency screen,
not an allocation winner or an asymptotic claim. Use the plotted trajectory
and scoring intervals, not this single endpoint alone.

### Data derivation and reproducibility

#### Actual roots on every iteration, not just snapshot windows

![Actual total and per-player roots at every logged iteration for L and E arms, log-log](../figures/natural_units_69_roots_each_iteration.png)

The trainer records `roots_by_player` on **every completed iteration**. These
are the actual allocated root counts after the safety guard, not nominal K,
snapshot averages or estimates from cumulative counters. The curves above are
unsmoothed. L's common prefix is shown separately; fork curves start after it.
The L curves largely overlap at equal iteration because they share the same
iteration-based root schedule. Different LR changes how quickly they advance
along that schedule in time, and the tree size generated by those roots.
E's steps reflect its root controller, normally updated every 50 iterations.

![Per-iteration edges, realized edges per root and traversal-to-online-fitting ratio, log-log](../figures/natural_units_69_iteration_work_and_cost.png)

Faint lines are individual observations; solid lines are centered 51-iteration
medians for readability. The first 100 iterations are shaded only as a visual
diagnostic period. **They are not evidence that the trees have settled.** E20's
edges/root continue changing substantially after that period; roots increase
as its controller compensates. Choose a calibration window from observed
stability, and continue recording changes afterwards.

The latest 100-iteration medians in this export are:

| Arm | Actual combined roots/update | Own edges/root | Traversal / online-fitting time |
| --- | ---: | ---: | ---: |
| L1 | 9,984 | 93 | 2.19 |
| L3 | 9,408 | 102 | 2.40 |
| L10 | 6,912 | 97 | 1.81 |
| E42 | 64,608 | 94 | 8.80 |
| E82 | 50,496 | 119 | 7.95 |
| E43 | 62,208 | 98 | 8.75 |
| E20 | 21,312 | 299 | 16.74 |

The ratio includes traversal and the regret-plus-online-strategy fitting times
logged inside each iteration. It **excludes Q refits, O4, checkpoint writing,
switching and evaluation**. It does not measure end-to-end rental efficiency.
E20 also uses a smaller traversal microbatch, so equal claim-edge counts do
not imply equal traversal speed. L's smaller workloads bring fitting much
closer to traversal cost than E's do. The cost balance at a proposed 100k-edge
budget is still unmeasured; do not linearly extrapolate these ratios into a
benchmark result.

#### Why E20's edges cost more, and what the fitting ratio means

A [later read-only cost summary](../data/cfr69_cost_summary_20261014.json)
uses the latest 100 completed iterations of each arm. These are different
training stages, not a paired timing benchmark:

| Arm | Root microbatch | Traversal batches/update | Own edges/update | Traversal time | Regret-plus-online-strategy time | Traversal microseconds/own edge |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L1 | 1,024 | 10 | 0.93M | 0.472s | 0.216s | 0.508 |
| E42 | 1,024 | 64 | 6.05M | 2.752s | 0.313s | 0.454 |
| E82 | 1,024 | 50 | 6.03M | 2.417s | 0.304s | 0.401 |
| E43 | 1,024 | 62 | 6.04M | 2.804s | 0.319s | 0.463 |
| E20 | **128** | **167** | 6.29M | **5.601s** | 0.332s | **0.875** |

Each cell is a separate median, so dividing the displayed medians need not
exactly reproduce another column. E20's eight-times-smaller root microbatch
was selected for fresh-workload memory safety. Despite fewer roots, it makes
about 2.7 times as many traversal calls as E43: repeated setup, depth loops,
kernel launches and smaller early inference batches are a plausible major
source of its roughly doubled per-edge cost. These counts establish the
implementation difference, not its exact causal share. A frozen matched
microbatch benchmark would be needed to separate it from tree shape.
Opponent expanded rows/own edge are approximately one in all these windows,
so a large increase in opponent-row count per own edge is not the explanation.

The traversal/fitting **time** ratio is useful for cost accounting but is not
a measure of whether the regret network learned enough. Making traversal
twice as fast would halve it with the same sampled data and Adam steps.
E20 actually retains fewer regret rows per update than E43 while using the
same 24 steps; its high time ratio partly reflects slow traversal, not less
fitting exposure. Also, timed regret work includes aggregation and before/after
fit diagnostics, not just optimizer steps.

Use tree breadth and timing as proxies, not definitions of data quality and
learning quality. Additional measures are per-action inclusion probabilities,
baseline residuals, distinct information sets, fitting draws per retained
row and performance of the fitted policy. They still do not replace the
evaluated average-policy outcome. The final common depth-one evaluation is
now 60 minutes, with the results above. E42's additional 60–73.42-minute
training window is included in the timing summary, but has no new O4 policy
or quality point. That distinction matters when comparing cost and outcomes.

The [compressed per-iteration export](../data/natural_units_69_iterations_20261014.jsonl.gz)
contains 40,521 completed records, including the shared prefix, actual seat
root counts, edges, Q readiness and timing. It was collected read-only from
the running trainer after the earlier snapshot export, so its endpoint is
later than the allocation maps. These are archived observations, not new
experiments. All per-iteration plots rebuild from this local file.

#### Snapshot-window derived dataset

The new [derived CSV](../data/training_natural_units_20261014.csv) contains
481 observations, including window roots/update, edges/update and edges/root
where available. Each observation identifies its evaluator and work source.
Rows without logged edges retain missing edge fields: roots are not converted
to edges using an assumed fanout.

- **18-claim neural runs:** align O4 evaluations to the thinned cumulative
  training counters. Use exact matching rows where present; otherwise linearly
  interpolate cumulative counts within the saved range. Never extrapolate.
- **18-claim table schedules:** derive roots/update from differences in exact
  cumulative root counters. The new plot includes the locally archived
  K=1,024, K=16,384, ramp-up and ramp-down series, not all historical arms.
- **30 claims:** difference the archived snapshot counters. Its edges begin
  after the unlogged prefix; exclude first windows when deriving breadth.
- **69 claims:** read only completed snapshot markers and their exact matching
  training rows on the trainer. Join them to frozen evaluation results by arm,
  snapshot and iteration. L counters include their shared prefix.

For adjacent observations, each window uses differences in total work:
edges/update = Δedges/Δiterations; edges/root = Δedges/Δroots. First 18- and
69-claim windows include all accounted work before the first observation.
The counters measure visits, not unique claims or information sets.

Frozen 69-claim inputs are the [training-work export](../data/natural_units_69_work_20261014.json)
and [dashboard export](../data/natural_units_69_dashboard_20261014.json).
On 15 October the dashboard export's depth-one scores were replaced read-only
with the trainer's rescored values (42,800 games per seat instead of 10,000);
its other fields are unchanged. Rebuild all eight figures and the CSV locally with
`python scripts/plot_training_natural_units.py`. This reads saved results and
does not train, evaluate new games, or change the running experiments.

## 6. Increasing roots and interpreting a floor

A plausible schedule is sufficient breadth from the beginning, relatively
few roots while policies change rapidly, and more roots later when smaller
advantages are harder to distinguish from noise. This is a testable
hypothesis. Sparse states may remain singletons despite additional roots,
and better sampling cannot by itself repair inherited network error.

A slower early recipe might eventually overtake a faster one if its better
estimates permit continued improvement. But large batches are not guaranteed
a better floor. We need to distinguish:

- target noise and nonlinear clipping;
- regret-network fitting, capacity and interference;
- errors inherited through recurrent network-defined targets;
- average-network fitting and reservoir coverage;
- a weak evaluation method that stops revealing improvements.

Straight log-log segments suggest approximately power-law progress over the
observed range. Parallel segments suggest an efficiency offset, not a proven
common asymptote. Bends are evidence to investigate, not proof of a hard floor.
In particular, the 18-claim low-K table continuations kept improving through
levels that an earlier noise-floor interpretation would have ruled out.

## 7. Minimum accounting for the next comparisons

For every arm, retain the following separately by player and over windows:

1. Actual roots, expanded own edges, opponent work and tree depth.
2. Edges/root and edges/iteration, alongside the expansion schedule.
3. Regret visits, distinct information sets and fitted rows after aggregation.
4. Fitting steps, batch, LR, time and target-to-policy fit diagnostics.
5. Averaging method, weighting, reservoir occupancy and refit cost.
6. Policy quality versus time, iteration, cumulative roots and cumulative edges,
   using the same evaluator within a comparison.

Report target changes and achieved budgets explicitly. Never substitute a
target for measured work. Keep both GPU-training time and end-to-end rental
time: O4 fitting, Q fitting and transfers still cost money when excluded from
the training clock.

**Working principle:** choose the amount of exploration within a deal, the
amount of data before each update, and the effort spent learning that update
as separate decisions. Increase data per update when update quality—not just
update frequency—has become the bottleneck. Our results motivate this framing;
they do not yet specify a universal schedule.

A [tiny nine-protocol from-scratch calibration](../experiments/69_claim/2026-10-14_07-01-49_69_claim_small_budget_allocation_calibration.md)
has now measured the initial breadth range and projected roots at small edge
budgets. It covers approximately 260–5,200 edges/root, but the broadest initial
protocol allows only about 19 total roots at 100k edges. These are cold-policy
projections, not settled allocations or evidence of policy improvement.

## 8. The fixed-budget screens (figures refreshed 16 October, 10:32 UTC)

This section covers the two screens, not L or E. Both have now stopped:

- the [18-arm screen](../experiments/69_claim/2026-10-14_07-19-33_69_claim_small_budget_expansion_lr_screen.md):
  nine expansion schedules, each at regret LR 1e-4 and 3e-4;
- the [ten-arm follow-up](../experiments/69_claim/2026-10-14_16-18-15_69_claim_expansion_fitting_and_lr_screen.md)
  on a second 5090: wider sustained caps, caps proportional to the remaining
  legal claims, more fit steps, and higher LRs.

Both start from scratch with seed 17. Their root controllers target
**200k own-claim edges per iteration**, with a 1:4 player split, so this is the
fixed-budget question from section 2: with edges per update held fixed, should
they go to more deals or broader trees?

### Where each arm sits

![Roots per iteration against edges per root for the two running screens, both log-log, with the 200k-edge diagonal](../figures/natural_units_69_screens_allocation.png)

The earlier edges-per-update map would put every arm on one horizontal line
at 200k. The map above uses roots per update instead, as in the second
allocation map. Holding edges per update fixed puts every arm on the dotted
200k diagonal, so its only free coordinate is how far along that diagonal it
sits. Left means many shallow deals; right means few broad ones.

Each line joins an arm's 500-iteration windows. Trees are broadest in the
first window, narrow sharply in the second, then broaden again slowly. For
example, full/30/15/2 at LR 3e-4 went from 520 to 484 and then up to 607
edges per root.

The narrowest arm, full/2/2, runs about 2,300–2,500 roots per iteration. The
broadest, full/24/24 and 50% of remaining claims, run under 300.

### What each iteration does

The allocation map summarises each arm by 500-iteration windows. The next
four figures go down to single iterations, using every logged iteration of
all 28 arms. Like the trajectory figures, each panel highlights one group and
draws the other arms in grey. Faint lines are raw iterations; solid lines are
running medians.

#### Roots per update

![Actual roots per iteration against iteration, both log-log, three highlighted panels](../figures/natural_units_69_screens_iteration_roots.png)

These are the **actual** roots each update used, after the controller, summed
over both players. The 1:4 player split holds throughout. Every arm starts
with few roots because cold trees are huge. Roots then climb for about 100–500
iterations as the trees shrink, and settle into a band set by the schedule:

- about 2,200–2,500 per iteration for full/2/2;
- about 850 for full/8/8;
- 250–400 for full/24/24, 50% of remaining claims and full/30/15/2.

After the climb, several first-screen arms drift slowly **down** again. That
is the controller compensating as trained trees broaden.

#### Achieved data per update

![Sampled own-claim edges per iteration against iteration, with the 200k target](../figures/natural_units_69_screens_iteration_edges.png)

The controller hits its target closely once the trees stop changing quickly.
After iteration 200, every arm averages 200k edges per iteration. The
iteration-to-iteration spread is 2–4% for narrow schedules and 5–7% for the
broadest (full/20/10/2, full/30/15/2, full/24/24, 50% of remaining), because
a few large trees move the total more when there are fewer roots.

Before that, updates run **below** target. The worst case is full/24/24, at
about a quarter of the target around iteration 15.
Trees shrink faster than the controller may add roots: at most 1.5× every five
iterations. Most arms are back within 10% of 200k by iteration 50; the
slowest took 80–110 iterations.

#### Realised tree size

![Realised own-claim edges per root against iteration, three highlighted panels](../figures/natural_units_69_screens_iteration_breadth.png)

Edges per root is an outcome, not a setting. On the very first iteration it
ranges from about 270 (full/2/2) to about 17,000 (full/24/24). Untrained
policies rarely call, so games are long. Trees then shrink by about 3× to 22× over
the first few hundred iterations as the policies learn to call. The broadest
schedules keep the largest trees: full/24/24 ends near 750 edges per root,
full/2/2 near 85.

Later, the 3e-4 arms broaden again more than their 1e-4 twins. This is the
same effect as in the breadth-trajectory figure: better-trained policies seem
to play longer games.

#### What dominates an iteration

![Wall time per iteration split into traversal, regret fit, online strategy fit, and the amortised O4 refit and checkpoint/arm-switch costs, for every arm on each trainer](../figures/natural_units_69_screens_iteration_time.png)

Each bar is wall time per iteration, in two parts:

- **Solid segments** are work done inside every iteration: traversal,
  regret fitting and online strategy fitting. Each is the median of the arm's
  latest 200 iterations.
- **Hatched segments** are work done once per 500-iteration block, divided by
  500. The O4 refit and publish is 5,000 warm-started steps per player at
  batch 16,384. Checkpoint write and arm switch covers the compressed rolling
  checkpoint written before O4, then process start and checkpoint restore for
  the next arm in the rotation.

The hatched costs come from the trainers' timestamps
([block timing data](../data/cfr69_screen_block_timing_20261015.json)). Q
refits add about 1 ms per iteration on the first trainer and 6–13 ms on the
second, and are not drawn. Compare bars within a panel, since the two hosts
differ by about 2–3×.

On the first 5090, a typical 500-iteration block looks like this:

| Step | Wall time | Per iteration |
| --- | ---: | ---: |
| Training (traversal + fits) | about 155–175 s | about 0.31–0.36 s |
| O4 refit and publish | about 133 s | about 0.27 s |
| Rolling checkpoint write | about 89 s | about 0.18 s |
| Switch to the next arm (start + restore) | about 55 s | about 0.11 s |

- **Block boundaries take most of the wall time on the first 5090: 60–68%.**
  Training itself is only about a third. The measured training minutes used
  everywhere else in this note exclude all of it.
- **Within training, traversal and fitting are roughly even** (traversal is
  43–54%). With only about 200k edges per update, the fixed regret fit (24
  steps of batch 4,096, about 115 ms) is as large as the traversal. That is
  why every schedule costs about the same per iteration.
- **On the second 5090 the boundary share is lower, 27–41%,** because its
  training is slower. O4 there takes about 220 s per block. Traversal is
  65–69% of training time for every 24-step arm. full/24/24 was at 81% while
  its traversal batch was stuck at 32 roots, and fell to the others' level
  once the batch rose.
- **More fitting is visible directly.** 48 and 96 steps take regret fitting
  from about 320 ms to about 570 ms and 1,060 ms per iteration on that host.
  96 steps makes an iteration about 1.4× as long as the 24-step reference in
  full wall time, and 1.7× in training time alone.
- **The second screen's last blocks ran at first-5090 speed.** From 00:40 UTC
  on 15 October its regret fit took about 5 ms per step instead of 13. The
  second-5090 bars therefore use each arm's latest 200 iterations before
  then.

The boundary costs are mostly an artefact of how the screens run: 18 or 10
arms rotating on one GPU in 500-iteration blocks, each with an O4 snapshot.
A single long run with O4 every 30 measured minutes and hourly checkpoints
would spend a few per cent there. They still set how fast the screens
progress in real time.

### Quality at equal work

![Depth-one CALL score against edges per root at equal iterations, three panels, log-log](../figures/natural_units_69_screens_quality.png)

Because every arm spends about 200k edges per iteration, equal iterations
mean roughly equal cumulative edges: about 400M at 2,000 iterations. Each
panel compares arms at one such point. The x-axis is the window's realised
edges per root. Bars are 95% Monte Carlo scoring intervals only.

**First screen at 2,000 iterations**, LR 3e-4:

| Schedule | Edges per root | Roots per iteration | Depth-one score |
| --- | ---: | ---: | ---: |
| full/2/2 | 89 | 2,258 | 0.413 |
| full/4/2 | 110 | 1,823 | 0.371 |
| full/8/2 | 153 | 1,310 | 0.365 |
| full/12/6/2 | 232 | 864 | 0.347 |
| full/20/10/2 | 399 | 503 | 0.328 |
| full/4/4 | 133 | 1,509 | 0.327 |
| full/8/4 | 191 | 1,045 | 0.325 |
| full/30/15/2 | 607 | 330 | 0.311 |
| **full/8/8** | **233** | **858** | **0.263** |

What the panels show:

1. **Breadth per deal is not the deciding variable.** full/8/8 and
   full/12/6/2 sit at the same point on the allocation map, about 232 edges
   per root and 860 roots per iteration. Yet they score 0.263 against 0.347.
   full/30/15/2 explores 2.6× more per deal than full/8/8 and is clearly
   worse. What differs is **where** the breadth goes: schedules that keep
   several claims open at every later own decision beat those that are wide
   early and collapse to 2.
2. **Wider sustained expansion helps, with no clear gain beyond 16 claims.**
   Second screen, 24 regret steps, LR 3e-4:

   | Arm | Edges per root at 1,500 | 1,000 iterations | 1,500 iterations | 2,000 iterations |
   | --- | ---: | ---: | ---: | ---: |
   | full/8/8 reference | 241 | 0.305 | 0.270 | 0.265 |
   | full/12/12 | 355 | 0.271 | 0.254 | 0.232 |
   | full/16/16 | 490 | 0.273 | 0.246 | 0.231 |
   | full/24/24 | 745 | 0.282 | 0.256 | |
   | 25% of remaining claims | 303 | 0.273 | 0.245 | |
   | 50% of remaining claims | 673 | 0.279 | 0.252 | |

   Every wider arm beats the reference by 0.014–0.025 at 1,500 iterations.
   At 2,000, full/12/12 and full/16/16 lead it by about 0.033.
   full/16/16 and 25% of remaining claims are best; full/24/24 is no better
   than full/12/12. Expanding a share of the remaining claims does about as
   well as a fixed cap of similar breadth.
3. **Learning effort matters as much as allocation.** All full/8/8, with only
   fitting or LR changed:

   | Arm | 500 | 1,000 | 1,500 |
   | --- | ---: | ---: | ---: |
   | 24 steps, LR 3e-4 (reference) | 0.376 | 0.305 | 0.270 |
   | 48 steps | 0.341 | 0.275 | 0.247 |
   | **96 steps** | **0.311** | **0.254** | **0.234** |
   | 24 steps, LR 6e-4 | 0.339 | 0.276 | 0.251 |
   | 24 steps, LR 1e-3 | 0.343 | 0.269 | 0.243 |

   96 steps is the best second-screen policy at every snapshot. Its lead over
   the reference narrows from 0.051 at 1,000 iterations to 0.036 at 1,500, and
   over 48 steps from 0.021 to 0.013. More fitting buys earlier progress, and
   the gain may keep shrinking.

   The higher LRs now rank clearly: 1e-3 beats 6e-4 at both 1,000 and 1,500
   iterations, and both beat 3e-4 by about 0.02–0.04. An earlier
   1,000-iteration reading of 0.302 for 1e-3 rested on very few games; with
   full scoring it is 0.269.

   Fitting harder and a larger step size each match or beat the wider
   expansion arms, without changing breadth.
4. **LR 3e-4 beat 1e-4 for every schedule.** The gap at 2,000 iterations
   ranges from 0.024 (full/8/4) to 0.080 (full/2/2). The fit diagnostics
   agree. At 1e-4 each fit moves the network about 0.25–0.39 of the gap to its
   targets; at 3e-4 it moves about 0.42–0.50.
5. **The two trainers reproduce policy quality, not throughput.** The second
   screen's full/8/8 reference scored 0.305 at 1,000 iterations and 0.265 at
   2,000; the first screen's full/8/8 at LR 3e-4 scored 0.307 and 0.262. At
   1,500 they differ by more than scoring error (0.270 against 0.286), so a
   single snapshot can move by about 0.015 between otherwise identical runs. At iteration 1,000 the first
   trainer logged 6.12 measured minutes, versus 25.66 on the second: 4.2x
   slower for similar sampled edges. This is an operational difference, not
   evidence that the second trainer learns worse per edge. Both used
   traversal batch 512 at this point; microbatch and Q-record settings had
   changed during the screens, so this is not a clean hardware benchmark.

### Every policy over training

![Depth-one CALL score against cumulative edges for every scored snapshot, four panels highlighting first screen at 3e-4, first screen at 1e-4, the second screen, and the unit- and √-weight Stage A and overnight arms, log-log](../figures/natural_units_69_screens_trajectories.png)

The three panels above compare arms at single points. This figure shows every
scored O4 snapshot instead, with each arm's snapshots joined over training.
Each of the first three panels highlights one screen group in colour; every
other screen arm is drawn in grey behind it, so all 28 trajectories can be
compared in any panel. The x-axis is cumulative own-claim edges, so a vertical
slice is an equal-work comparison.

The fourth panel adds the later arms whose regret records no longer carry
inverse path probabilities as weights. These are Stage A (dashed, hollow
markers) and the overnight screen (solid). All use **unit weights** except
Wsqrt-8, which uses their **square root**. They are described in the
[regret-weight proposal](../experiments/69_claim/2026-10-15_01-05-46_69_claim_regret_weights_lr_steps_and_additive_q.md)
and the [overnight screen](../experiments/69_claim/2026-10-15_04-35-00_69_claim_unit_weight_overnight_screen.md).
Its x-axis runs to 10B **actual** sampled edges, and every screen arm is drawn
in grey behind it. Scores are as of 15 October, 23:18 UTC, with 43–69k games
per seat behind each. Three arms were continued, with Q refitted every 500
iterations instead of every 5 minutes: A2 and A3 from 1B to 4B, and W1-42
from 1.5B to 4B. The A2 fork (green) continues A2 from 4B to 6B at LR 3e-4.
The forks from its end are in the
[next subsection](#plateau-forks-larger-updates-break-the-plateau).

- **The leader and the laggard have not changed.** full/8/8 at LR 3e-4 has
  led the first screen at every snapshot from 100M to 400M edges, and full/2/2
  has been last in its LR group throughout. Some mid-ranked arms swap places,
  for example full/4/4 overtaking full/20/10/2 at 3e-4, so the middle of the
  single-point ranking is less settled than its ends.
- **The second screen is ahead at equal work.** At 300M edges its wider,
  better-fitted and higher-LR arms (0.234–0.256) are all below the first
  screen's best policy at the same work, full/8/8 at 3e-4 (0.286). Six of them
  are already at or below that arm's 500M-edge score (0.251). full/8/8 with
  96 fit steps (0.234) is the best screen policy at 300M; full/12/12 and
  full/16/16 reach 0.232 and 0.231 at 400M.
- **The curves are still falling.** No arm has flattened by the latest
  snapshot, so these comparisons say which recipes are ahead, not where any of
  them will stop.
- **Unit weights move every curve down.** At 500M edges, unit-weight
  full/8/8 (W1-8) scores 0.200 against 0.251 for the same recipe with the old
  weights. full/4/2 drops from 0.351 to 0.243. At 300M, W1-8 (0.215) is already
  below every arm in both screens, including 96 fit steps (0.234).
- **With unit weights, regret fitting is the knob that matters; breadth is
  not.** At 1B edges:

  | Arm | 1B edges | Training minutes |
  | --- | ---: | ---: |
  | A3: 48 steps | **0.152** | 33.3 |
  | A4: 96 steps | 0.154 | 58.6 |
  | A2: LR 1e-3 | 0.159 | 22.9 |
  | A1: LR 6e-4 | 0.164 | 23.7 |
  | A5: LR 6e-4, 48 steps | 0.168 | 36.8 |
  | A8: 2 of the 7 uniform slots chosen by Q value | 0.171 | 28.0 |
  | W1-8: full/8/8 | 0.176 | 27.0 |
  | A6: full/8/4 | 0.178 | 25.7 |
  | A7: full/12/12 | 0.179 | (controller bug) |
  | Wsqrt-8: √ weights | 0.180 | 27.4 |
  | W1-42: full/4/2 | 0.188 | 27.0 |
  | A9: 1M edges/iteration, 48 steps | 0.200 | 12.5 |

  The width variants (8/4, 8/8, 12/12) sit within 0.003 of each other. Every
  change that moves the regret network further or more accurately per update
  helps: more steps at 3e-4, or a higher LR at 24 steps. Doing both (A5) is
  worse than either alone. Each score carries about ±0.005 of scoring error,
  and identical runs have differed by 0.015 at a single snapshot, so A8's
  lead is not established. A9 makes a fifth as many updates per edge with too
  little fitting for its data, so it trails on this axis.
- **More fitting gives a lasting lead.** A4 (96 steps) and A5 lead W1-8 by
  about 0.037 at 100M edges. At 1B, 48 steps (A3) is 0.025 ahead and 96 steps
  (A4) 0.022. A3 and A2 are also ahead at equal training time, A2 by the
  most. W1-8's minutes include a slower fixed-batch start, which slightly
  flatters every other arm on time. See the
  [recipe-space note](69_claim_unit_weight_recipe_space.md).
- **A2 and A3 end level, and both flatten.** W1-8 was still improving at 2B
  edges (0.147). Continued to 4B:

  | Edges | A2: LR 1e-3, 24 steps | A3: LR 3e-4, 48 steps |
  | ---: | ---: | ---: |
  | 1.5B | 0.155 | 0.148 |
  | 2B | 0.143 | 0.151 |
  | 2.5B | 0.135 | 0.143 |
  | 3B | **0.131** (67 min) | 0.136 |
  | 3.5B | 0.136 | **0.131** (112 min) |
  | 4B | 0.136 (91 min) | 0.133 (128 min) |

  Each score carries about ±0.004 of scoring error. Both reach about 0.131,
  the best 69-claim scores so far, and neither improves after that. A2 gets
  there with 40% less training time. A3's lower LR and doubled fitting stop
  at the same level, so the plateau is unlikely to be A2's LR alone. At 4B, A2
  beats J 52.3% head to head. A fork of A2 at 4B with the LR dropped to 3e-4
  (green in the fourth panel) scores 0.130–0.131 out to 6B. That confirms the
  LR is not the limit. See the
  [A2 extension note](../experiments/69_claim/2026-10-15_18-31-48_69_claim_a2_lr1e3_extension.md).
- **W1-42 (full/4/2) caught up, then flattened.** On its continuation it
  scores 0.160 at 2B, 0.146 at 2.5B, 0.143 at 3B, 0.147 at 3.5B and 0.143 at
  4B. W1-8 had 0.147 at 2B. So the narrow tree reaches W1-8's level about
  0.5B edges later. It finished flat, about 0.012 above A2's and A3's best.

### Plateau forks: larger updates break the plateau

![Plateau forks from the A2 fork at iteration 30,000, and second forks from D at 33,000: depth-one score against total sampled edges (log scale) and extra training minutes, and win rate against J](../figures/cfr69_plateau_forks.png)

Seven arms resume the A2 fork at 6B edges (iteration 30,000), each changing one
thing about how the work is split into updates. Three more resume D after its
first 3B (iteration 33,000). In this note's units:

| Arm | Resumes | Edges per iteration | Regret steps per iteration | Regret steps per 1M edges | LR |
| --- | --- | ---: | ---: | ---: | ---: |
| C: control | A2 fork | 200k | 24 | 120 | 3e-4 |
| F | A2 fork | 200k | 48 | 240 | 3e-4 |
| L | A2 fork | 200k | 24 | 120 | 1e-4 |
| LF | A2 fork | 200k | 48 | 240 | 1e-4 |
| M | A2 fork | 500k | 60 | 120 | 3e-4 |
| D | A2 fork | 1M | 120 | 120 | 3e-4 |
| DL | A2 fork | 1M | 120 | 120 | 1e-4 |
| D24 | D at 3B | 1M | 24 | 24 | 3e-4 |
| D10 | D at 3B | 1M | 120 | 120 | 1e-3 |
| D2M | D at 3B | 2M | 120 | 60 | 3e-4 |
| D4M | D2M at 10B | 4M | 120 | 30 | 3e-4 |

The expansion stays full/8/8, so edges per root barely move: 233 for C and
252 for D since the fork. D's extra edges per iteration come from roots: about
3,960 per iteration against C's 860. C, M and D therefore do nearly the same
work per edge, with the same fitting per edge. They differ in how many edges
each policy update sees.

- **More edges per update is the change that helps.** D falls from 0.131 to
  0.115 in 3B extra edges. The control C reaches 0.127 at the same edges.
  Paired on the same games, D's lead is 0.013 [0.011, 0.016]. M (500k) lands
  between them, at 0.121.
- **Progress comes in steps.** After 3B, D and its second forks were flat for
  1.5–2B edges near 0.113, then all fell again. Flat stretches of 1–2B
  between drops of 0.002–0.004 recur throughout.
- **Larger updates keep improving, in long steps.** D2M (2M edges) and D4M
  (4M, forked from D2M at 10B) each looked flat for 5–7B, then fell again: D2M
  to 0.094 at 30B and D4M to 0.091 at 33B. D8M (8M, forked from D4M at 18B)
  matches D4M at every matched edge count, so above 4M a larger update buys
  speed, not a better policy per edge.
- **The learning rate matters only late, with large updates.** Lowering it
  (L, LF, DL) did nothing. Raising it to 1e-3 at 1M edges (D10) did nothing
  until 6.5B, then helped: 0.0047 below D at 11B, and still falling.
- **Extra fitting does not help.** Doubling the steps per edge at 200k (F, LF)
  changed nothing. At 1M edges, D24, with a fifth of D's regret steps, ends
  level with D, in 44% of the time.
- **Larger updates are also cheaper.** D uses about 18 training minutes per
  1B edges, against C's 22: more roots per iteration keep the GPU busier. Of
  D's 18 minutes, about 10 are regret steps. With 120 steps per update, D2M
  takes 11 minutes per 1B edges, D4M 8 and D8M 6.3; D24 (24 steps per
  1M-edge update) takes 8. At 8M, traversal (4.1 minutes per 1B at every
  size) is two thirds of the time, so further doubling saves little.
- **The head-to-head results agree.** Against J, D4M wins 53.41% at 33B and
  53.34% at 17B, D2M 53.26% at 10B and 53.14% at 6B; D24 at 6B won 53.09%, D at 3B 52.95%, C 52.78% and A2
  52.32%.

So late in training the useful unit is edges per update, not total edges.
The same 3B edges, split into 3,000 updates instead of 15,000, give a
clearly better policy. Halving the number of updates twice more helped
again; a third halving (8M) only made it cheaper. The fitting needed scales with updates rather than
edges: 120 regret steps per update were enough at 1M, 2M, 4M and 8M edges.

One cost grows with run length. The O4 average weights each iteration by t,
and t barely changes once updates are large, so the average is close to a
plain average over all edges since iteration 1. By D4M at 33B, the last 1B
edges hold only 3% of it, against 16.5% at D's fork, and half its weight is
more than 17B edges old. Improvements therefore
reach the published policy more and more slowly.

The forks are scored on the evaluator VM (scores at 17 October, 12:07 UTC),
which scores the fork point about 0.001 above the trainer's scorer. See
[plateau forks](../experiments/69_claim/2026-10-16_11-36-06_69_claim_plateau_forks_first_results.md).

### Breadth and quality together

![Depth-one CALL score against window edges per root, every snapshot of every arm joined over training, three highlighted panels, log-log](../figures/natural_units_69_screens_breadth_trajectories.png)

This plots the same snapshots against each window's realised edges per root
instead of cumulative edges. Each arm traces a path. Hollow circles mark its
first snapshot (500 iterations) and diamonds its latest. Moving down is
improvement; moving sideways is the trained policy changing how broad its
trees are under a fixed expansion schedule.

- **Most arms trace a hook.** Between the first and second snapshots, trees
  narrow sharply as the policies stop playing near-random games, so the path
  runs down and to the left. After that, quality keeps improving while the
  trees slowly broaden again, so the path turns down and to the right.
- **Each schedule keeps its own breadth band.** Paths move mainly vertically
  within a band set by the schedule. Nothing converges towards a common
  breadth, so breadth per deal is a property of the recipe, not something
  training settles.
- **At LR 3e-4 the trees end up broader than at 1e-4.** At 2,000 iterations:

  | Schedule | 1e-4 | 3e-4 |
  | --- | ---: | ---: |
  | full/8/2 | 127 | 153 |
  | full/8/8 | 175 | 233 |
  | full/20/10/2 | 311 | 399 |
  | full/30/15/2 | 476 | 607 |

  (edges per root). Better-trained policies seem to play longer games. That
  costs roots at a fixed edge budget, yet these arms still score better.
- **In the second screen, the wide arms sit lowest at about 350–800 edges per
  root.** full/8/8 with 48 steps reaches the same level at about 240,
  through more fitting rather than more breadth.

### Fitting effort, wall time and draws per edge

At equal sampled-edge work, the fit-step ordering is much larger than the
scoring error at every snapshot so far: 96 < 48 < 24. This strengthens the hypothesis that the regret
update was under-fitted *early in this recipe*, but it does not prove that
regret fitting alone caused the difference. Longer fits also change measured
training time and thus the iteration at which scheduled Q fits occur. Their
cost must be compared against extra iterations on the **same** trainer before
choosing 96 steps as the production setting. Counting block-boundary costs,
96 steps costs about 1.5× the reference's wall time per iteration. The
18-claim fit-step study did not establish a sustained benefit merely from
increasing fit steps.

The duplicate reference reveals where wall time differs, using the two
iteration-1,000 log rows (both at batch 512 and about 194k sampled edges):

| Component | First 5090 | Second 5090 |
| --- | ---: | ---: |
| Traversal | 0.179 s | 0.660 s |
| Regret fit | 0.117 s | 0.316 s |
| Strategy fit | 0.042 s | 0.047 s |
| Full iteration | 0.339 s | 1.023 s |

The second traversed fewer roots (810 versus 955) and nearly the same sampled
edges, yet traversal took 3.7x longer and regret fitting 2.7x longer. This
rules out "only O4/evaluation is slow" and "only more roots" as explanations.
It does **not** distinguish GPU clock/power, host-to-device overhead, kernel
behavior, or changed Q-record collection. A matched profile on the two hosts
is needed before using second-host wall time to reject a learning recipe.

More steps do not simply mean previously generated rows finally get seen.
At 1,000 iterations the second-screen full/8/8 arms have roughly 800–900
roots/update, with last-update rates of tens of regret records per root.
Even 24 steps draw 98,304 rows **per player** with replacement each update;
many records can be revisited. More fitting may improve approximation of a
moving target, but it cannot by itself reduce the target's Monte Carlo error.
An additional useful axis is **optimizer row draws / sampled own-claim edge**:
at the nominal 200k-edge update, 24/48/96 steps draw 196,608 / 393,216 /
786,432 rows across both players, or approximately 0.98 / 1.97 / 3.93
draws per edge. This is fitting intensity, **not** the fraction of distinct
generated records seen; edges and regret rows are different objects, and
draws repeat. It helps compare the allocation and fit-step screens without
mistaking more traversal data for more optimization.

The first screen now has every arm at 2,500 iterations. Its full/8/8 arm
continues to lead at 0.251; the weaker full/2/2 arm is 0.391 at the same LR.
The wide-first, narrow-later full/30/15/2 arm was 0.311 at 2,000 and 0.291 at
2,500, despite using more edges/root than full/8/8. This supports keeping
breadth **down the tree**, not maximizing width at the first decision. At 24
steps, the second screen favours 12–16 sustained claims or 25% of the remaining
claims. full/24/24 did not improve further at 1,000 or 1,500 iterations. Each
of breadth, fit steps and LR helps on its own. How they combine is untested;
96 steps with a 16-claim cap or LR 1e-3 is the obvious next cross.

### Best next comparisons

1. Let the first screen finish every arm's 2,500-iteration O4 snapshot, then
   pause that rotation and leave its evaluator and dashboard running. Its main
   allocation/LR ranking is already visible; more of the same is lower value
   than completing the second screen.
2. Continue the second screen past 1,500 iterations. Compare 24/48/96 steps on
   the same VM by **cumulative edges and wall time**, including O4 and Q
   fitting. 96 steps kept its lead through 1,500 iterations, but the margin
   is narrowing. Check whether it persists or merely buys earlier progress
   with more optimizer work. Do not infer a long-run floor from these scores.
3. Next, isolate selection rather than adding another broad cap: keep a
   sustained 8–16-claim budget and compare uniform sampling with Q-guided
   inclusion **at matched measured edges/update**, using the same fit/LR
   recipe. Rank candidate claims by predicted *advantage relative to the
   current policy value*, not raw Q alone; retain a probability floor and
   optionally spend extra probability where Q residuals are uncertain.
   Always include CALL and preserve nonzero inclusion for every legal claim,
   with the existing inverse-probability correction. Audit inclusion
   probabilities and the size/variance of corrections before a long run;
   deterministic top-Q would be biased and could starve important actions.

### Limits

- One seed per arm. The first screen reached 2,500 iterations on every arm
  (about 500M sampled edges each); the second reached 1,500 on every arm and
  2,000 on three (about 300–400M).
  These are early trajectories, not convergence tests.
- Depth-one scores are lower bounds on exploitability, scored by one fixed
  responder.
- Equal iterations are equal **edges**, not equal time. The second 5090 is
  about three times slower per iteration at identical settings, and the
  48- and 96-step arms spend more time fitting.
- The 200k budget is itself a choice. These screens say nothing yet about
  whether larger updates would beat more frequent ones (section 2's second
  decision), or about the June-style later phases with more edges per update
  and a lower LR.

### Reproducing

Three frozen files feed the eight figures in this section:

- [`cfr69_screen_allocation_20261015.json`](../data/cfr69_screen_allocation_20261015.json):
  500-iteration window totals of edges, roots and iterations per arm, plus
  every completed depth-one score, refreshed 15 October at 15:08 UTC from the
  trainer's logs (the dashboard tunnel was down; the window totals reproduce
  the earlier dashboard export exactly). It holds
  only the 28 screen arms; later experiments on the same dashboard are
  filtered out. `python scripts/plot_cfr69_screen_allocation.py`
  rebuilds the four allocation and quality figures; `--fetch` refreshes the
  file once from the live dashboard on port 18783.
- [`cfr69_unit_weight_trajectories_20261015.json`](../data/cfr69_unit_weight_trajectories_20261015.json):
  the fourth trajectory panel's data. For each Stage A and overnight arm it
  gives every scored O4 snapshot with its actual cumulative sampled edges,
  measured training minutes and depth-one score. It was copied read-only on
  15 October at 21:00 UTC from the trainer's `snapshots.jsonl`,
  `training.jsonl` and `depth1_results.json`. The same plotting script reads
  it.
- [`cfr69_screen_iterations_20261015.jsonl.gz`](../data/cfr69_screen_iterations_20261015.jsonl.gz):
  every logged iteration of all 28 arms, copied read-only from the trainers'
  `training.jsonl` files (refreshed 15 October at 15:08 UTC, after both
  screens stopped). It holds actual roots and sampled edges by player,
  traversal and fitting seconds, traversal batch sizes and fit-movement ratios.
  `python scripts/plot_cfr69_screen_iterations.py` rebuilds the four
  per-iteration figures, using the block timing export
  [`cfr69_screen_block_timing_20261015.json`](../data/cfr69_screen_block_timing_20261015.json)
  for the amortised costs. That export was not refreshed: the second screen's
  log mirror has no snapshot timings, and the second 5090 refused SSH.

Both scripts read saved logs and scores only; they do not train or evaluate
anything.
