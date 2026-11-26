# Larger openings and better fitting: frozen-policy diagnostic

**Final precision review, 23 November13:30UTC:** both large openings completed
512 trajectories per seat.64k gap **2.637% [1.721,3.553]**;256k gap
**1.884% [1.012,2.756]**. Paired256k-over64k reduction **0.753pp
[-0.410,1.916]** remains uncertain.64k-over-projected4k is **2.125pp
[0.302,3.947]** on their common256/seat panel. The figure is refreshed;
earlier sections preserve their historical smaller-panel results. The raw
control extension was stopped with its prefix retained. All scheduled
projected panels finished; original learning resumed07:50UTC. Full
[overnight interpretation](2026-11-23_05-45-00_range_conditioned_continuation.md#overnight-analysis-23-november-1330-utc).

**Latest review, 23 November04:05UTC:**64k is now2.821% gap at256 trajectories
per seat;256k is0.958% on its completed128/seat panel and is being extended.
The best point estimate has changed with more samples. See the
[interim precision results](#interim-precision-results-23-november0405utc).
The figure reflects these latest completed panels, with sample counts shown.

**Queue launched, 23 November02:26UTC:** higher-precision scoring is running.
The64k and256k candidates will reach512 trajectories per seat; both4k controls
will reach256 per seat. All original samples and saved openings are reused.
Learning is preserved in memory and automatically resumes after this finite
queue. The original tables preserve the **initial64/seat screen**; the latest
results appear in the interim section at the end.
Live progress and interim completed panels are on dashboard18813.

**23 November, initial64/seat review:** all four initial own-D1 comparisons finished.
Projected fitting plus a 64k opening expansion has the best point estimate:
**1.273% D1 gap**, versus **5.419%** for existing fitting plus 4k expansion.
The paired gap reduction is **4.146 percentage points [0.540, 7.752]**.
This is a promising exploratory result from 64 public trajectories per seat,
not a precise strength ranking or a true-exploitability bound. The 256k opening
did not improve the point estimate further. Uniform four-ply search also
**fits the 32GiB GPU**; its 128-update feasibility probe completed successfully.
The unchanged indefinite learner resumed at01:36UTC and is in human cycle25.
See [completed comparisons](#completed-comparisons-23-november) below.

## Question

Can we obtain stronger policies by spending substantially more computation on
the opening, by fitting the deployed continuation game correctly, or both?
The earlier 16k-edge screen was too small and too noisy to settle this.

The immediate aim is to map useful directions before committing to another
long learning run. No new self-play labels are generated for these candidates.

## Frozen comparison

Both models start from human cycle21 of the coherent-continuation learner.
They received the same 4,000 additional Adam updates on the same saved replay,
with the same minibatches and restored optimizer state:

- **Existing fitting:** its original unconstrained payoff parameters.
- **Projected fitting:** bounds the payoff after each optimizer step, matching
  the bounded game actually used by search.

The [fitting review](2026-11-22_20-22-37_coherent_continuation_fitting_review.md)
found lower held-out error for projected fitting. This study adds the first
matched playing-strength comparisons, reported below.

## Search dimensions

| Candidate | Initial public tree | Added edge budget | Final updates | Purpose |
|---|---|---:|---:|---|
| Existing-fit reference | Full 2 ply | 4,096 | 4,096 | Matched reference |
| Projected-fit reference | Full 2 ply | 4,096 | 4,096 | Isolate fitting |
| Projected large opening | Full 2 ply | 65,536 | 4,096 | Substantial selective depth |
| Projected 256k probe | Full 2 ply | 262,144 | 128 initially | Time and memory feasibility |
| Full four-ply probe | Full 4 ply | 0 | 128 initially | Uniform breadth feasibility |

Selective expansion uses two growth stages, 16 preliminary CFR+ updates per
stage, and the current reach score with its exploration floor. It adds two
plies at selected frontier nodes, up to depth8. These are **additional public
edges**, not private-hand rows or search iterations. All246 private hand types
remain present. Final-tree probes at128,256,1,024 and4,096 updates record the
restricted leaf game's residual, opening probabilities, time and GPU memory.
That residual is not whole-game exploitability.

The larger budget applies only to the literal opening. Later search stays at
512 updates with the existing4,096-edge growth budget and opponent-value
handoffs. The current policy plays the first action from the opening in each
seat, then resolves after its own action. Deeper opening search influences
those first actions and the inherited handoff values; this experiment does
not silently switch to committing to the whole opening tree.

## Scoring and interpretation

The first screen is64 public trajectories **per seat per candidate**, on a
common seed panel. It uses normalized D1 responses to the actual deterministic
average policy. Private compatible hands are integrated exactly; hybrid152
rollout controls reduce public-action variance. These controls do not supply
the attacker's choices. Every completed trajectory is saved for extension.

Report both seat win rates and `100% - P1 win% - P2 win%`, with95% sampling
intervals. Also report paired differences on the common panel. These intervals
exclude D1's weakness, selection bias and continuation approximation error.
Promising or ambiguous practical differences should receive additional scores;
a small noisy pilot cannot rule out an approach.

## Preservation and efficiency

- The learner is temporarily suspended in memory, preserving its unfinished
  cycle24. The finite coordinator resumes it in `finally`; a separate watchdog
  also resumes it if the coordinator disappears.
- Existing learner source, optimizer, replay and checkpoints are unchanged.
- Large opening results are saved atomically. A new compact cache retains all
  played opening rows and the exact handoff information used by the current
  policy. A CPU correctness test passes; the GPU checks every relevant opening
  row and handoff before scoring.
- Larger memory tests use the measured smaller solve's peak allocation with
  a margin. A suspended learner still owns GPU memory: a probe rejected by this
  guard is not proof that it cannot fit on an otherwise free32GiB GPU.
- No files are deleted and no VM is stopped or destroyed.

## Where to watch and reproduce

Dashboard: <http://localhost:18813>. During diagnostics it shows the candidate,
search progress and completed own-D1 scores; historical learning curves remain.

VM61054688, under
`artifacts/pbs_sog_learning_lab_20261121/opening_idea_study_20261122/`:

- `queue.json`, `status.json`, `events.jsonl`: live progress and errors.
- Each candidate: configuration, opening convergence curve, reusable opening,
  per-trajectory scores and final result.
- `pause_receipt.json` and `resume_receipt.json`: learner preservation.

Scripts: `run_pbs_opening_idea_study.py`,
`queue_pbs_opening_idea_study.py`, `pbs_sog_opening_cache.py`.

## Results and decisions

![Opening convergence, timing, behavior and whole-game scores](../../figures/pbs_opening_scale_20261122.png)

### 23:06 UTC: substantially more opening search is affordable

| Frozen candidate | Actual public edges | Opening time,4,096 final updates | Peak allocated GPU memory |
|---|---:|---:|---:|
| Existing fit,4k expansion | 6,646 | 100.3s | 0.34GiB |
| Projected fit,4k expansion | 6,647 | 100.2s | 0.34GiB |
| Projected fit,64k expansion | 68,088 | **123.1s** | 2.29GiB |

This is10.2 times as many edges for1.23 times the opening wall time on the same
5090. The GPU absorbs much more work per iteration at this scale. This strongly
supports testing larger openings; it does not yet establish better play.

The resulting behavior is dramatically different even with the same projected
continuation model:

| Opening, weighted by the exact deal distribution | High card | Pair | Restricted-game residual, pp |
|---|---:|---:|---:|
| Existing fit,4k expansion | 0.005% | 84.565% | 0.00385 |
| Projected fit,4k expansion | 0.314% | 95.440% | 0.00567 |
| Projected fit,64k expansion | **89.449%** | 10.345% | 0.03749 |

The residual is50 times the centered-payoff best-response sum, expressed in
percentage points. These small residuals show that each restricted game is
solved fairly accurately. They do **not** show that either continuation model
or the resulting whole-game policy is accurate. Expanding the tree changes the
surrogate game itself: explicit decisions replace learned terminal payoffs.
This is why low local residuals can coexist with very different openings.

This shifts the priority toward testing richer opening trees over simply
adding many more updates to the same small tree. It also makes continuation
consistency a concrete issue to investigate if larger trees fail in real play.
High-card frequency itself is not a strength metric.

### 23:22 UTC: the old growth budget excludes low-claim branches

The two growth passes split the4,096-edge budget into2,048 edges each.
Expanding a frontier with `m` higher legal claims by two plies costs
`m*(m+5)/2` public edges in the implemented topology. In particular:

| Last claim at the two-ply frontier | Higher claims remaining | Cost to expand two more plies |
|---|---:|---:|
| High card2 | 67 | 2,412 |
| High card6 | 63 | 2,142 |
| Pair1 | 62 | 2,077 |
| Pair2 | 61 | 2,013 |

Therefore the first small growth pass **cannot expand any two-high-card
sequence**, regardless of its score. The measured first passes spend2,047 or
2,048 edges on affordable branches, leaving at most2,049 for the second pass;
the same exclusion then persists. This is an allocation limitation of the
chosen schedule, not an indexing or legality bug. The larger budget makes
those early branches affordable. The earlier short16k screen allowed them too,
but had insufficient scoring precision to rule out useful improvements.

An additional economical future comparison is to hold total edges fixed while
changing how they are divided between growth passes and when branches are
selected. A large nominal budget and useful early coverage are different things.

The compact cache passed all relevant GPU opening-row and handoff checks, and
the dashboard passed browser, zoom-retention and mobile-layout checks.
Each saved opening is **10.33MiB**, including both seats' initial played rows
and all required first handoff summaries. It does not grow with unused deep
rows. The deep solver still needs its working tensors while solving.

The memory guard skipped the larger probes while the suspended learner held
most of the card. Only9.8GiB was free. The full-four-ply tree has
**1,024,235 public edges and919,311 public nodes**. Its extrapolated reserved
memory exceeds the card, but that is a conservative estimate affected by
allocator fragmentation; we have not yet attempted the isolated full-GPU solve.

### Queued full-GPU follow-up

After the first three64/seat screens, the preserved learner finishes and saves
cycle24, including its usual evaluation. Then the follow-up coordinator uses
the entire GPU for a256k-expansion,4,096-update opening and a full-four-ply,
128-update feasibility probe. A256k opening score follows. The original
indefinite learner is restored afterward from its saved optimizer and replay.

An isolated full-four-ply CUDA memory failure, if encountered, is recorded as
a feasibility result and does not discard learning progress. No repeated large
solve is automatically launched to chase that failure. Progress is in
`full_gpu_followup.json`; the final restoration is in`full_gpu_resume.json`.

Whole-game strength comparisons are running; no winner is claimed yet.

### First completed scoring panel

| Candidate | Trajectories per seat | P1 win vs own D1,95% CI | P2 win vs own D1,95% CI | Own-D1 gap,95% CI |
|---|---:|---:|---:|---:|
| Existing fitting,4k opening expansion | 64 | 46.891% [44.613,49.170] | 47.689% [46.058,49.321] | 5.419pp [2.617,8.222] |

This panel took15.77minutes. It establishes the matched reference on the new
seed panel; the projected-fit and larger-opening results are still pending.
The wide interval is why it should not be ranked against an earlier selected
checkpoint by point estimate alone. The planned paired comparisons use these
same64 seeds in each seat. All trajectories are retained for extensions.

Two focused CPU checks now pass: compact opening parity and the expansion-cost
exclusion above, verified against actual constructed trees. The CUDA cache gate
also checks every first-action row and required first handoff against the full
opening cache. The scorer checks the frozen payoff hash before using an opening.

## Provisional map of the next choices

1. **More explicit opening search:** now supported by measured cost and a
   substantial behavioral response; strength tests are the deciding evidence.
2. **Projected fitting:** addresses a concrete mismatch between fitting and
   deployment. It improves fixed-data errors, but its standalone D1 screen
   must be read before treating it as a stronger policy.
3. **Better growth timing:** current selection uses only16 updates per stage.
   Opening behavior moves considerably during the final solve. A later test
   could spend128–256 updates on selecting the tree, or regrow after it settles,
   while holding the final edge budget fixed. This has not been tested here.
4. **Use the deeper opening's later actions:** the current policy re-solves
   after its first action instead. Keeping more of the computed block is a
   distinct policy change requiring consistent handoff ranges and bounds; it
   should not be conflated with the present opening-only comparison.
5. **Repeated learning from stronger openings:** only after an attractive
   frozen-search recipe emerges. New targets would then come from that policy's
   actual queries. More replay updates under the old raw/clipped mismatch are
   a lower priority.

## Completed comparisons, 23 November

### Own-D1 scores

All four candidates used the same frozen source cycle21, the same 4,000 extra
fitting minibatches, the same public scoring seeds, and 4,096 final opening
CFR+ updates. Only the fitting rule and opening expansion budget differ.
Later search remains512 updates with4,096 extra edges. Each score integrates
private compatible deals and samples64 public trajectories per seat. The
attacker responds to each candidate's actual averaged policy, separately.

| Fitting / added opening edges | P1 win vs own D1, 95% CI | P2 win vs own D1, 95% CI | D1 gap, 95% CI | Scoring time |
|---|---:|---:|---:|---:|
| Existing / 4k | 46.891% [44.613, 49.170] | 47.689% [46.058, 49.321] | 5.419% [2.617, 8.222] | 15.77 min |
| Projected / 4k | 46.797% [44.898, 48.695] | 49.447% [47.937, 50.956] | 3.757% [1.331, 6.182] | 12.41 min |
| **Projected / 64k** | **49.428% [47.478, 51.379]** | **49.298% [47.913, 50.684]** | **1.273% [-1.119, 3.666]** | 14.62 min |
| Projected / 256k | 47.153% [44.965, 49.340] | 50.210% [48.774, 51.646] | 2.637% [0.020, 5.254] | 18.73 min |

Gap is `100% - P1 win% - P2 win%`; lower is better. A negative sampling lower
endpoint does not imply negative true exploitability. These are D1 proxy
measurements, not upper bounds on exploitability against a stronger attacker.

The common-seed comparisons are more informative than comparing marginal
interval overlap:

| Change | P1 gain, pp | P2 gain, pp | Reduction in D1 gap, pp, 95% paired CI |
|---|---:|---:|---:|
| Projected vs existing fitting, both4k | -0.094 | +1.757 | +1.663 [-1.908, 5.234] |
| 64k vs4k, both projected | +2.632 | -0.148 | +2.483 [-0.687, 5.654] |
| 256k vs64k, both projected | -2.276 | +0.912 | -1.364 [-4.881, 2.153] |
| Projected64k vs existing4k | +2.537 | +1.609 | **+4.146 [0.540, 7.752]** |

The combined change has a positive nominal95% interval. It is still an
exploratory comparison among several candidates; the separate fitting and
opening effects on the combined gap remain uncertain. In particular, the
64k-to-256k difference does not establish that256k is worse. Confirm the
64k candidate with more saved-opening trajectories before calling it a
reliable improvement over the historical best or hybrid152k.

### Compute, behavior and coverage

| Candidate | Public edges | Final updates | Opening wall time | Peak allocated / reserved GPU memory | P1 high-card / pair opening |
|---|---:|---:|---:|---:|---:|
| Existing4k | 6,646 | 4,096 | 100.3s | 0.34 / 0.50GiB | 0.005% / 84.565% |
| Projected4k | 6,647 | 4,096 | 100.2s | 0.34 / 0.50GiB | 0.314% / 95.440% |
| Projected64k | 68,088 | 4,096 | 123.1s | 2.29 / 3.82GiB | 89.449% / 10.345% |
| Projected256k | 264,696 | 4,096 | 346.8s | 8.29 / 14.17GiB | 53.060% / 46.772% |
| Uniform four-ply feasibility probe | 1,024,235 | **128** | **93.0s** | **22.55 / 29.76GiB** | 50.233% / 46.072% |

The full-four-ply probe is **not strength-tested**, and its shorter update
budget makes its opening mix unsuitable for comparing converged policies.
Its restricted-game residual is1.075pp at128 updates, versus0.0375pp and
0.0477pp for the64k/256k selective solves at4,096 updates. Its measured CFR
update time was79.5s: a simple linear projection puts4,096 updates near42min,
plus setup/inspection. That longer solve has not been measured or queued.
Uniform breadth is feasible, but is materially costlier than the selective
openings when given the same update count.

The earlier memory guard was deliberately conservative while the learner
occupied most of the card. The isolated full-GPU probe overturns its66GiB
extrapolation: the actual solve completed with22.55GiB allocated. No CUDA OOM
occurred in that probe. This is a useful distinction between an estimate and
a measurement.

Under the256k opening's final averaged **surrogate-game** strategy profile,
1.09% probability reaches an unexpanded ply2 frontier and60.61% reaches a ply4
frontier; the remainder calls earlier. The learned continuation payoff is
selected with0.49% and29.03% total probability at those frontiers respectively.
These are self-profile coverage numbers, not coverage guarantees against D1.
Although max depth8 is allowed, the measured256k topology's leaves are at
plies2 and4: its budget mostly buys wider four-ply coverage, not six/eight-ply
search. Growth limits and growth allocation should be reported separately.

### Interpretation and next priority

1. **The opening deserved more attention.** With the same projected model,
   a larger tree changes opening behavior and gives a promising P1 score.
   The small budget's inability to expand low-claim branches is a concrete
   mechanism for biased coverage, not just a conjecture about insufficient
   CFR+ iterations. High-card frequency itself remains no strength guarantee.
2. **There is no demonstrated monotonic edge-to-strength relationship yet.**
   The256k candidate has an intermediate high-card mix and an intermediate
   gap. Sampling uncertainty, early branch selection after only16 updates,
   changed leaf locations, and later policy handoffs could all contribute;
   this screen does not identify which explanation is responsible.
3. **Projected fitting remains attractive but needs repeated-learning evidence.**
   It corrects the raw/deployed-payoff mismatch and improves held-out errors.
   The isolated4k playing comparison is suggestive, not conclusive. None of
   these candidates underwent another data-collection/learning round.
4. **First confirm64k; then test growth allocation.** Reusing the saved
   openings avoids repeating their construction. More precise64k/reference
   scores and a fixed-edge comparison with more settled branch selection
   have greater immediate value than jumping directly to a long uniform
   four-ply learning run. These are recommendations, not newly launched jobs.

### Current run and saved evidence

Both finite coordinators completed. The learner finished/saved/evaluated
human cycle24, then restarted from its own rolling checkpoint at01:36:22UTC,
PID277538, preserving its optimizer and replay. At01:53UTC it had collected
48 games and31,392 unique queries for human cycle25 and was labeling them;
the GPU was active. About60GiB remained free. The projected candidates and
larger openings have **not** replaced the production recipe.

The unchanged learner's latest cycle24 result is P1 **47.306% [46.093,48.520]**,
P2 **48.468% [47.446,49.490]**, gap **4.226% [2.639,5.813]**,128 trajectories
per seat. Cycle22's gap was3.649%; the new result provides no resolved evidence
of recent learning improvement or regression. It used a different seed panel
from this frozen study and should not be substituted for its matched control.

Local compact evidence:
`artifacts/pbs_opening_idea_study_20261122/evidence.json`, `paired.json`, and
`learner_evaluations.jsonl`. The figure above was regenerated from completed
results. Remote `full_gpu_followup.json` and `full_gpu_resume.json` record
completion and restoration. No new experiments or artifact deletions were
performed during this results review.

## Why the opening behavior changes so much

The4k/64k/256k labels describe **additional public edges**, not CFR+ updates.
Each projected candidate uses the same fitted payoff matrices and4,096 final
CFR+ updates. What changes is which future decisions are represented explicitly.

For a branch selected for expansion, the difference is:

```text
Small tree:
P1 opens -> P2 replies -> P1 chooses CALL or an estimated continuation payoff

Expanded branch:
P1 opens -> P2 replies -> P1 can CALL or make any legal raise
                                   -> P2 can CALL or make any legal raise
                                              -> CALL / estimated continuation
```

An immediate CALL always uses the actual cards' exact outcome. The synthetic
continuation choice at an unexpanded frontier uses a frozen learned payoff
matrix, indexed by latest claim and the two private hands. Expanding moves
that approximation farther away and introduces actual raising decisions,
responses, and the hand ranges induced by those actions. CFR+ now solves a
**different approximate game**, rather than just solving the old one longer.

For example, after P1 high-card1 and P2 high-card2, a full two-ply expansion
costs2,412 edges. The old per-pass allowance was only2,048, so that branch
could not be deepened regardless of its selection score. The larger budget
removes this restriction. Expanding high-card branches can change the relative
attractiveness of low versus high openings, while also changing the opponent's
best responses. It is not merely discovering a better action for one fixed
opponent.

The final projected opening high-card probabilities were0.314%,89.449%,53.060%
for4k,64k,256k respectively. Their predicted P1 win rates in their own solved
surrogate games were50.830%,50.769%,50.817%. This illustrates that a large
change in strategy need not accompany a large change in aggregate predicted
game value. It **does not** establish hand-by-hand indifference or equal real
strength: these predictions come from different approximate games. A useful
hypothesis is that small relative action-value changes are moving substantial
probability mass, but we have not measured action gaps to prove that here.

Finally, later search uses the same algorithm and budget, but inherits the
opening's changed hand reaches and opponent-value handoffs. It is therefore
not identical later play bolted onto a different first-move distribution.
We should judge the complete resulting policies, which is what own-D1 scoring
does. More edges need not monotonically improve their strength when the
frontier payoffs remain approximate and branch selection uses a short solve.

## Precision extension launched, 23 November02:23UTC

User authorization: tighten the64k comparison and schedule tighter256k scores.
The fixed sample plan is:

| Candidate | Initial trajectories / seat | Final trajectories / seat |
|---|---:|---:|
| Projected64k | 64 | **512** |
| Projected256k | 64 | **512** |
| Projected4k control | 64 | 256 |
| Existing-fit4k control | 64 | 256 |

All four first advance to128, then256 per seat, in the order64k,256k,
projected4k,existing4k. The two larger openings then advance to512. Saved
trajectory indices are extended, not restarted. The same seed panel,
control variates, opening snapshots, fitted matrices and512-update later
resolver are retained. No new opening solve, fitting or policy selection is
performed in this queue.

Based on measured times, expect approximately5–6 hours total. At unchanged
variance, the larger candidates' individual gap95% half-widths would shrink
from about2.4–2.6pp to0.85–0.93pp. Their paired gap-difference half-width would
shrink from3.52pp to about1.24pp. These are planning estimates, not guaranteed
precision; the final report will use the observed variation. Results stream
through dashboard18813, with complete panels after each candidate block.

Coordinator277857 (`queue_pbs_opening_precision.py`) paused learner277538 in
memory during cycle25 labeling. Its unfinished labels, optimizer and replay
remain intact. It resumes the same process in `finally`; a separate watchdog
also restores learning if the coordinator fails, after terminating only its
verified scoring child. The watchdog's safety ceiling is9h; learning itself
remains indefinite. A transient empty`/proc/cmdline` during child startup was
handled by validating the recorded command and process start time; the guard
was replaced without interrupting scoring. At02:26UTC projected64k P1 had
advanced to77 samples, confirming the old64-sample prefix was retained.

The GPU and scorer code were not changed. Preflight checked all indexed
scores/seeds, candidate settings, and saved-opening hashes; the scorer also
validates its model's payoff hash against the opening. Completed-block
snapshots are retained as`result_128_per_seat.json`, etc.; original results
are retained as`result_initial64.json`.

Additional remote logs in the same study directory:

- `precision_queue.json`, `precision_events.jsonl`: schedule and lifecycle.
- `precision_preflight.json`: settings, opening hashes and starting counts.
- `precision_results.md` / `.json`: updated scores and paired differences
  after every completed candidate block.
- `precision_pause.json`, `precision_resume.json`: learning preservation.
- Per-candidate`*_precision.log` and the original append-only match logs.

No artifacts were deleted and no instance was stopped or destroyed.

## Interim precision results, 23 November04:05UTC

All four policies have completed128 trajectories per seat. Projected64k has
also completed256 per seat; projected256k is currently extending to256. The
table uses **completed two-seat panels**, excluding partially appended scores.
Policy weights and cached openings have not changed during this extension.

| Fitting / extra opening edges | Completed trajectories / seat | P1 win,95% CI | P2 win,95% CI | D1 gap,95% CI |
|---|---:|---:|---:|---:|
| Existing /4k | 128 | 46.601% [44.834,48.369] | 48.239% [47.109,49.369] | 5.159% [3.061,7.257] |
| Projected /4k | 128 | 47.006% [45.812,48.200] | 48.906% [47.835,49.977] | 4.088% [2.484,5.692] |
| Projected /64k | 256 | 48.442% [47.456,49.427] | 48.737% [47.922,49.553] | 2.821% [1.542,4.100] |
| Projected /256k | 128 | 49.017% [47.540,50.494] | 50.024% [49.075,50.974] | 0.958% [-0.797,2.714] |

The initial64k estimate1.273% has moved to2.821%, while256k moved from2.637%
to0.958%. These are additional observations of the same frozen policies,
not learning changes. The initial ranking was uncertain, as anticipated.

Using the **same first128 trajectories in each seat** for paired comparisons:

| Change | D1 gap reduction, pp,95% paired CI |
|---|---:|
| Projected4k vs existing4k | +1.071 [-1.446,3.589] |
| Projected64k vs projected4k | +0.893 [-1.363,3.148] |
| Projected256k vs projected64k | +2.237 [-0.254,4.728] |
| Projected64k vs existing4k | +1.964 [-0.661,4.588] |
| Projected256k vs existing4k | **+4.201 [1.765,6.637]** |

The larger-opening direction remains promising, and256k currently has the
strongest estimate. The direct256k-versus64k interval still includes zero;
the planned512/seat comparison remains important before choosing a budget.
These are interim nominal sampling intervals, not corrections for repeated
looks or an upper bound on true exploitability. The paired128-sample changes
are not the differences between mixed-count estimates in the first table.

At04:04:59UTC the active256k scorer had reached243/256 P1 samples. Queue job6/10
was running without a recorded error; GPU work was active. Learning remains
intentionally paused in memory and resumes after both controls reach256 and
both larger candidates reach512 per seat. No queue settings changed during
this review. Compact evidence, paired differences and the figure were refreshed
locally. The plotting script now excludes partial extensions from its paired
calculations, keeping them aligned with completed score panels.

## Precision update, 23 November 04:28 UTC

Both larger openings have now completed **256 public trajectories per seat**.
The frozen models, saved openings and indexed seed panel are unchanged.

| Extra opening edges | P1 win, 95% CI | P2 win, 95% CI | D1 gap, 95% CI |
|---|---:|---:|---:|
| Projected / 64k | 48.442% [47.456, 49.427] | 48.737% [47.922, 49.553] | 2.821% [1.542, 4.100] |
| Projected / 256k | 48.945% [47.988, 49.902] | 49.588% [48.923, 50.253] | 1.467% [0.301, 2.632] |

On their common 256 trajectories per seat, the paired gap reduction for 256k
relative to 64k is **1.355 percentage points [-0.329, 3.038]**. The direction
is promising; this interval still includes no improvement. These are nominal
sampling intervals from an interim look, not bounds on true exploitability.

Queue 277857 is healthy on job 7/10, extending the projected 4k control to
256 per seat. The existing-fit control follows, then both larger openings
extend to the planned **512 per seat**. Learner 277538 remains intentionally
paused in memory; its automatic resume and watchdog remain in place. No job
or algorithm settings changed. GPU utilization was 100% at the status check.
The compact evidence, paired comparisons and figure above were refreshed.
