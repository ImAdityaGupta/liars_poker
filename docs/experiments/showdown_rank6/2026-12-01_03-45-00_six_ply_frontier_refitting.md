# Six-ply frontier data, continuation refitting and policy evaluation

## Scope and deadline

Authorized 1 December 2026, 03:45 UTC, for ten hours (through about 13:45 UTC).
Use old RTX5090 **63261329** only. Production **63415361 stays untouched**.
Reference is its immutable full checkpoint **2580**, average window **2263–2580**.
Keep reference regrets, average sums, environment and tree unchanged.
The missing fixed-opponent panels were separately authorized after that window;
they finished at 15:15 UTC. Their backup was verified and research 63261329 stopped
with disk retained at 15:17 UTC. Production 63415361 continued unchanged.

## Results summary — final, 15:17 UTC

| Work | Status / finding |
|---|---|
| Source own-D1 and min-raise-twice-D1 | Complete at 64 / 192 residual trajectories per seat respectively |
| Source vs H152 / 2x2_50 | Complete at128/seat each:51.368% [51.048,51.688] vs H152;50.077% [49.925,50.228] vs2x2_50 |
| Frontier collection / augmentation | Complete:262,144 games,22,134 frontier visits,6,411 distinct labeled PBSs |
| Three matrix fits | Complete in about21 minutes total; weighted validation RMSE improves about14% |
| Augmentation comparison | Little extra benefit over refitting on original PBSs in this test |
| Selected bank | Warm augmented; original retained on25 claims |
| Separate200-update branch | Complete through2780; +100/+200 playable averages saved and CPU-validated; source unchanged |
| Refit policy evaluation | Source2580: 50.068% balanced [49.944,50.191] at 128 residual paths/seat; own D1: 50.328% [50.173,50.483]; minraise2-D1: 51.040% [50.299,51.780] at 192/seat |
| Independent prediction test | Complete:7.73% error reduction [4.17,11.58]; originals-only fit also improves, with no established augmentation benefit |
| New-policy prediction test | 5.31% lower error [2.16,8.54], but acting-player reduction only 0.88% [−1.37,3.06] |
| Stronger-label sensitivity | 17 positions: quadrupling tree budget and doubling updates changes labels much less than remaining prediction error |
| Concurrent later solves | Same eight solves: 107.5s serial / 102.6s with two workers; exact root/tree parity, only 1.047× faster; not adopted |
| Backup | Initial 42.6MiB and final 501MiB archives verified on laptop; all 11,942 final members hash-checked |
| Reference-panel preservation / shutdown | All512 new residual records and final plot verified locally; research63261329 stopped with disk retained, production63415361 still running |

**Main finding:** the new data improves continuation prediction and changes
opening behavior, but **does not establish stronger play**. The direct match
is 50.068% ±0.124 percentage points. Own-N2's paired change is −0.206 pp
[−1.128,+0.716], also inconclusive. Production retains its original matrices.

The **original source2580** does beat H152 in these fixed matches, but its
larger opening does **not demonstrate a head-to-head gain over2x2_50** at this
precision. This evaluates the old average window2263–2580, not the newer
production policy still training on the other GPU.

| Frozen policy / opponent | P1 win rate, 95% CI | P2 win rate, 95% CI | Balanced win rate, 95% CI |
|---|---:|---:|---:|
| Source2580 / own D1 | 50.146% [49.923,50.368] | 50.621% [50.595,50.647] | 50.383% [50.271,50.495] |
| Source2580 / minraise2-D1 | 52.656% [51.339,53.972] | 49.835% [49.106,50.565] | 51.246% [50.493,51.998] |
| Source2580 / H152 | 51.441% [51.121,51.760] | 51.295% [50.741,51.850] | **51.368% [51.048,51.688]** |
| Source2580 / 2x2_50 | 50.189% [49.990,50.388] | 49.964% [49.735,50.193] | **50.077% [49.925,50.228]** |
| Refit2780 / own D1 | 50.058% [49.753,50.364] | 50.597% [50.543,50.651] | 50.328% [50.173,50.483] |
| Refit2780 / minraise2-D1 | 53.107% [51.921,54.293] | 48.973% [48.086,49.859] | 51.040% [50.299,51.780] |
| Refit2780 / source2580 | 50.180% [50.000,50.360] | 49.956% [49.787,50.125] | **50.068% [49.944,50.191]** |

Counts per seat: source D1 64, refit D1 32, both N2 panels 192, direct match
128; both fixed-reference panels128. Each count is a sampled residual public path after exact opening
integration, with private hands integrated and fixed action controls. Balanced
means the mean of the policy's win rates in the two seats. These approximate
attackers do not certify true exploitability; scores above 50% show their
limitations. The direct-match P1 lower bound is 49.99956% before rounding.

### What this suggests next

1. Distinguish the frozen-source comparison from current production. The requested
   H152 and2x2_50 panels are now complete; this does not evaluate the later
   production average or establish lower true exploitability.
2. Favor more **distinct real frontier histories**, including relevant attacking
   distributions, before expanding the augmentation ratio. Originals-only
   fitting is competitive on both independent tests. This does not rule out
   better-designed augmentation.
3. Preserve the cheap 64k/512 labeling recipe until evidence calls for stronger
   teachers. The sensitivity check supports it locally, but cannot exclude
   shared bias from the original continuation leaves.
4. For a substantial evaluation speedup, batch independent adaptive later trees
   inside one solver. More outer game batching or two ordinary worker processes
   alone did not solve the bottleneck. This is a proposed engineering direction,
   not a measured speedup.

The branch kept the source's regrets **and** accumulated average. Its 200 new
updates contribute about 62.3% of the final linear-average weight. It is not a
fresh equilibrium under the new matrices, and the direct matchup also includes
the effect of 200 extra updates. No original-M2780 strength control was trained;
historical2780 data controls only the opening-behavior chart.

## Questions

1. Does the saved six-ply-plus-10M opening improve on 2x2_50 and H152, and how
   does it fare against own D1 and minimum-raise-twice then own D1?
2. Does learning on ranges actually reached by this opening improve the
   frozen 2x2 continuation game?
3. Can a short warm-start solve turn improved continuation targets into better play?

## Ordered, bounded agenda

- Verify direct average-policy reading, benchmark batched evaluation and cache
  reusable queries. Score a complete small cohort in each of four panels before
  topping up any panel. Preserve independent complete cohorts, never report only
  fast-finishing trajectories as the final sample. Use exact private-hand
  integration and action control variates where validated.
- Collect average-policy self-play frontier PBSs, grouping trajectories by a
  sampled private hand. The saved public ranges never condition on that hidden
  sampled hand. Retain originals and augment by borrowing ranges from different
  histories with **exactly the same latest claim**, compatible seat convention,
  and preferentially the same/similar sampled hand. Whole-pair and one-sided
  swaps are distinguished. No hand-coordinate permutation, nearby-claim swap,
  or reuse of labels after changing ranges.
- Split original source histories before augmentation; all descendants stay
  in their parent's split. Fresh local search supplies both conditional value
  vectors. Benchmark stronger trees and iterations on a small panel before
  allocating most of the labeling budget. Terminal teachers where feasible.
- Refit a separate 2x2 bank, preserving the original. Compare prediction,
  both heads, unmodified held-out PBSs, coverage, local decisions and inner gaps.
- If time permits, branch from saved regrets and average sums, change only the
  continuation bank, run roughly 200 updates, then compare on matched evaluation
  seeds. Label this as a warm-start mixed-history average, not a fresh converged
  equilibrium. Never overwrite the source checkpoint or production environment.

Evaluation receives bounded initial batches and roughly 20–25% of the budget,
adjusted from measurements; it must not prevent data collection and fitting.
Tiny cohorts are engineering/early estimates, not evidence of small differences.

## Current evaluation picture

![Source and refitted six-ply policy scores with confidence intervals](../../figures/pbs_six_frontier_scores_20261201.png)

The plots combine an exactly integrated opening contribution with independently
sampled residual paths. The ordinary-D1 residual is small; the forced-minraise
residual is much larger. Thus equal residual trajectory counts can produce very
different interval widths. These are approximate attackers, not true equilibrium
certificates. Fixed-opponent panels subsequently completed; their final scores
and reference figure are recorded in the results summary and final work-log entry.

![Actual frontier frequencies and the selected original and augmented PBS dataset](../../figures/pbs_six_frontier_coverage_20261201.png)

The expanded collection has21,395 frontier visits at ply6 and739 at ply8.
These are96.66% and3.34% **of frontier visits**, not of all games. The dataset
intentionally spreads coverage more evenly than raw visits, especially on early
claims. Vertical boundaries separate pairs, two pairs, trips, full houses and
quads. Validation histories receive no range augmentation.

To refresh the local figures after fetching the latest small reports:

```powershell
.venv/Scripts/python.exe scripts/fetch_six_frontier_reports.py
.venv/Scripts/python.exe scripts/plot_six_frontier_report.py
.venv/Scripts/python.exe scripts/compare_six_frontier_openings.py
```

![Refitted policy versus the saved original policy](../../figures/pbs_six_frontier_pairwise_20261201.png)

## Work log

### 03:46 UTC — old VM restarted

GPU healthy and idle; no Python training process. About61GiB free. Full images
2478 and2580 exist. No main-run changes or deletions. The reference opponent
assets were not on this machine; recovering only 2x2_50 and H152 from verified
laptop backups, rather than transferring a large new training checkpoint.

### 04:12 UTC — fast collection, scoring control, calibrated teacher

The checkpoint loads as a playable average in about one second, without replay.
Its averaging window contains 318 updates. CUDA initially selected an incompatible
compatibility library; using the established production library path restored
normal GPU operation. This was an environment issue, not failed hardware.

Collected **32,768 self-play games in 79.1 seconds**, grouped into repeated games
with a sampled private hand. 2,795 games reached the saved frontier, representing
2,422 distinct histories; 91.47% terminated within the opening. These proportions
describe this clustered collection sample, not an independently sampled strength
evaluation. The public ranges were never conditioned on the privately sampled hand.

After same-claim augmentation and exact PBS deduplication there are **5,395 inputs**:
2,403 originals, 2,987 one-sided recombinations and five additional whole-pair
recombinations. Whole-pair borrowing mostly reproduced an existing PBS, so those
duplicates need no fresh solve. There are 4,884 training inputs and 511 untouched
validation inputs, split by source history before augmentation. No nearby-claim
borrowing occurs. Rare early claims remain sparsely covered; their matrices will
remain unchanged unless there is enough evidence for a fit.

The first own-D1 and minraise-twice-D1 panels completed, with 16 public trajectories
per seat. These are engineering pilots: the intervals remain too wide for strength
claims. A new deterministic action control uses the frozen continuation matrices
and exact conditional hand integration. It changes only scoring. Both-seat algebra
checks passed (maximum independent calculation error 2.4e-9; expected correction
below 8e-17). Rescoring identical paths reduced sample variance by factors 4.3 and
12.5 for D1, and 20.5 and 11.5 for minraise-twice-D1. These tiny-sample ratios need
confirmation. No coefficient was fitted on evaluation outcomes.

Teacher throughput was swept through batches 8,16,32,64, and stopped upward when
the preceding measured allocation predicted excessive memory. At latest claim 28:

| Extra edges | Selected batch | 512 updates, seconds per label | Peak GPU GiB |
|---:|---:|---:|---:|
| 16,384 | 64 | 0.728 | 16.62 |
| 32,768 | 32 | 1.409 | 16.06 |
| 65,536 | 16 | 2.784 | 15.96 |

A matched teacher calibration compared 16k/32k/64k edges at 512 and 1,024 updates
on eight PBSs at each of four claims. At claim 16, changing 512 to 1,024 updates
shifted values by only about 0.003 RMSE, whereas a 32k tree differed from the 64k
teacher by 0.028. At claim 28 the corresponding differences were about 0.004 and
0.004. We therefore choose **64k extra edges, 512 updates, batch 16** for the first
label pass. Later claims are much cheaper, sometimes becoming terminal solves.
Teachers are fresh ungadgeted local solves with the original frozen matrices at
remaining leaves. They are stronger search targets, not oracle equilibrium values.

Opponent-file transfer is pending user approval: automatic approval review rejected
uploading the verified 2x2_50/H152 assets (~4 GB) to the old VM. Code transfers and
all other research work proceed. Main production has not been modified or queried
over SSH. Source checkpoint 2580 and its original environment remain unchanged.

### 04:30 UTC — bounded exact integration substantially reduces D1 sampling

Extended the existing exact-prefix integrator to the directly readable six-ply
checkpoint. It stops before an attacker query would require an unsaved defender
row. Nodes below probability 1e-5 are also left in the residual frontier, **not
discarded**. All terminal and residual probability sums to one. D1 action choices
at sampled integrated nodes match the independent actual-policy D1 implementation.

| Attack | Defender seat | Exact terminal probability | Residual probability | Integration seconds |
|---|---|---:|---:|---:|
| D1 | P1 | 91.007% | 8.993% | 20.91 |
| D1 | P2 | 98.547% | 1.453% | 15.65 |
| Minraise twice + D1 | P1 | 40.267% | 59.733% | 0.34 |
| Minraise twice + D1 | P2 | 57.786% | 42.214% | 3.44 |

These residual probabilities are **not** rates of actually leaving the saved
opening. Some positions remain because D1 would query hypothetical replies
outside it, or because we stopped a low-mass branch. The N=2 attacker reaches
such positions much more often, as expected from its purpose.

The conditional evaluator samples the retained frontier distribution, integrates
private hands, and uses the fixed matrix action control only after the sampled
start. A separate exact mean of a fixed frontier baseline reduces variance across
start positions. It does not reuse controls from already integrated opening moves.
Root-path parity passed for four seeded trajectories; 12 non-root always-call
cases match analytic scores. Initial conditional cohorts are 16 per seat, then
top-ups depend on measured uncertainty and runtime.

Direct policy-only publication was tested independently: all 3,088 tested action
rows and checked gadget bounds match the full checkpoint, and every solver state
value was unchanged by export. The first smoke test caught and fixed handling of
all-zero average chunks. The optional warm-start branch will retain regrets and
the 2262 averaging origin, publish directly playable policies every100 updates,
and keep checkpoint2580 fully resumable. Branch policy exports themselves contain
averages, not a second full set of resumable regrets.

Research monitor: **http://localhost:18115/**. Production stays on18114.

### 04:35 UTC — first conditional D1 estimates

With16 conditional residual trajectories per seat, frozen checkpoint2580 scores:

| Seat | Win rate | Preliminary95% interval |
|---|---:|---:|
| P1 vs own D1 | 50.153% | 49.860–50.445% |
| P2 vs own D1 | 50.607% | 50.573–50.640% |

The D1 gap is therefore approximately **−0.759 percentage points**, with a normal
approximation interval of **−1.054 to −0.465pp**. This is a weak-attacker diagnostic,
not negative true exploitability or proof of equilibrium. The exact prefix is
fixed and contributes no sampling error; the intervals reflect only the sampled
residual.16 residual samples are still a small pilot, so additional cohorts are
planned. The N=2 residual evaluation is now running. Cached later solves are
persisted and reused across scoring cohorts; no root CFR reconstruction is needed.

### 05:00 UTC — N=2 pilot, label audit, and fitting pipeline

The minraise-twice-then-D1 pilot has finished with16 residual trajectories per
seat. Source2580 wins **54.362% as P1 [50.866,57.858]** and **46.832% as P2
[43.779,49.885]**. These remain wide intervals. The P2 result makes this panel
the priority for a larger cohort; it does not establish a difference from50% yet.

An audit of448 fresh labels found maximum weighted zero-sum error5.46e-8,
mean local solve gap0.001045 utility and maximum0.003217. All values are finite
and within their payoff bounds; the immediate-call deviation is bounded by the
reported local solve gap. This checks the local targets, not their unseen
continuation accuracy.

A two-claim,2,000-update warm-fitting pilot completed in13.89seconds. At latest
claim24, untouched-history validation RMSE improved from0.3310 to0.2975. At
claim20 it did not improve, so the original matrices were retained. The pilot
has only6 and5 validation histories respectively and is not a playing-strength
result. Original and augmented rows receive roughly equal training weight.

To address that sparse early coverage, an additional262,144-game CPU-only
collection runs alongside GPU labeling. We will label a selected subset, aiming
for48 original training histories and16 untouched validation histories per
early latest claim (through26), plus same-claim one-sided range recombinations.
The original dataset and completed labels remain unchanged and reusable.

The optional200-update branch will retain the source regrets **and** average
sums. With the source's318 averaged updates, the next200 linear weights account
for about62.3% of the resulting average. Thus it is a mixed pre/post-refit
average, not a fresh average of the refitted game. It also changes both the
matrix and solve budget; its evaluation measures the practical branch, without
claiming a separately identified matrix-only effect.

### 05:18 UTC — data expansion and warm-start engineering complete

The larger input collection finished262,144 games in585seconds, yielding22,134
frontier visits and13,100 distinct histories. Selective early-claim additions
increase the deduplicated dataset from5,395 to**6,411 PBSs**, not to the size of
the whole expanded collection. All recombinations still use exactly the same
latest claim; validation histories remain untouched.

Reusing a compiled local solver across PBS batches gives bit-identical tested
labels and solver states after a complete reset. A larger update-only sweep
favored batch32, but final label inspection required additional workspace and
exceeded memory on an early claim. The queue automatically resumed at16, losing
only the unfinished batch; saved labels were retained. The correct end-to-end
memory test must include inspection. Inspection was then changed to reuse the
solver's reach workspace, with exact parity against the original inspection.
The already-running batch16 worker continues unchanged. Measured update-speed
gains from larger batches are only a few percent, not another order of magnitude.

The isolated branch uses a copy of the checkpoint's frozen runtime:1,584 source
modules were verified unchanged, with only study/publication helpers added.
A small changed-matrix checkpoint test preserved every regret and average exactly,
continued the original linear averaging counter, and exported a readable policy.
The full165-partition constructor also matches checkpoint2580's numerical layout.

Under the user's permission to clear duplicated current-run data from the old
VM, the superseded2478 image was removed after verifying2580's manifest, solver
hash and payload length. This reclaimed165.08GiB; about223.58GiB remains free.
The2580 source is preserved, and the main production VM remains untouched.

The durable queue now completes expanded labeling, audits labels, fits warm and
fresh banks for8,000 updates, then tops up source N=2 and N=0 residual scoring to64
per seat. Matrix selection and the optional200-update branch follow review of
those fit diagnostics. Research status and this queue are visible on18115.

### 06:05 UTC — precision test and augmentation comparison

The teacher continues at batch 16 with full FP32 arithmetic. A bounded test on
eight PBSs at each of claims 16, 28 and 44 compared library FP32, library TF32,
and the production solver's three-term tensor kernels. The latter kernels were
slower at these smaller batch shapes. Library TF32 gave only a **1.11–1.16×**
speedup. Its posterior-weighted value differences were small (0.00016–0.00026
RMSE), but individual counterfactual hand values moved by as much as 0.143.
Over 95% of its squared disagreement occurred on hands with posterior probability
below 1e-5. We therefore keep the original arithmetic. This is evidence of
sensitivity on rare hands, not proof that either target is a correct continuation
value in the full game. It also does not justify excluding rare hands: they can
become relevant after an opponent deviation.

The queue now includes three inexpensive fitting arms, all using the same saved
labels and untouched validation histories:

1. Warm initialization from the original 2×2 bank, with original and augmented
   PBSs given roughly equal training weight.
2. Freshly split experts around the original bank's mean, with the same data.
   This is **not** a completely random payoff initialization.
3. Warm initialization, using original PBSs only. This directly checks whether
   same-claim range recombination helps on naturally encountered histories.

Each uses 8,000 fitting updates and the existing half-uniform/half-posterior
hand-weighted loss. No extra loss-weighting experiment is added based only on
the precision test. Model selection uses validation; independent whole-policy
evaluation is still required. A whole bank will be selected, preferring the
intended warm augmented arm unless another improves frequency-weighted validation
RMSE by at least 2%. Claims that fail their validation gate retain the original
matrices. Source N=2 and N=0 top-ups follow the fits, before the optional branch.

About 1,900 of 6,411 labels were saved at 06:05 UTC. The label worker resumed
after the five-minute precision test. Production training remains untouched.

### 06:17 UTC — exact-zero support and automatic continuation

A CPU-only support audit found that the selected PBSs have positive reach on
only **4.27% of private-hand pairs on average**. Padding each existing batch of
16 to its largest support raises that fraction to **15.71%**. At claim 28 the
mean supports are about 51 actor hands and 32 opponent hands out of 246; at
claim 44 they are about 40 and 19. This uses exact zeros, with no probability
truncation. It identifies a worthwhile future implementation opportunity.

These fractions are **not runtime speedup estimates**. The engine shares a full
hand layout across a batch, and fitting still asks for counterfactual values on
off-support hands. Simply dropping those output rows would change the learning
problem. A correct implementation could solve the reached core compactly while
retaining a separate off-support evaluation, or use rectangular products against
only supported opponent hands. It needs its own equivalence and end-to-end tests;
we do not interrupt the current labels to build it tonight.

The durable queue now also selects the fitted bank and launches the isolated
200-update branch automatically if validation RMSE improves by at least 1%,
there are changed claims, at least 150 GiB is free, and at least 2.5 hours remain
before the research deadline. It exports playable policies at +100 and +200,
then evaluates +200 against N=2 and N=0 with 32 residual trajectories per seat,
topping N=2 up to 64 when time permits. Source top-ups come first. The original
checkpoint and production process remain untouched. A failed guard is reported
explicitly rather than launching an unsafe or unreviewed replacement.

Live scoring now publishes only the completed contiguous prefix of the
pre-sampled IID trajectory list. Work is grouped by depth for efficiency, so
averaging just whichever easy trajectories finish first would be biased.

#### What this dataset can establish

The 6,411 PBSs produce 6,411 × 492 = **3,154,212 scalar hand-value targets**.
They are correlated, and many refer to very low-probability hands. The complete
69-claim 2×2 bank has 69 × 4 × 246² = **16,702,416 payoff entries**. Consequently
this dataset does not identify a unique dense bank. That is not required, but
it makes warm initialization, regularization and separate-history validation
important. The main test is whether adapting the existing bank helps on the
new frontier distribution and then improves the resulting whole policy. A
lower validation RMSE alone is not a playing-strength conclusion.

### 06:35 UTC — matched-path variance audit

The laptop backup now includes the small per-trajectory scoring records, not
just aggregate scores. On the 16 conditional residual paths per seat, the
combined action and starting-position controls reduce variance relative to the
same terminal scores as follows:

| Panel | P1 variance reduction | P2 variance reduction |
|---|---:|---:|
| Ordinary D1 | 18.3× | 50.4× |
| Min-raise twice, then D1 | 2.0× | 3.4× |

These are noisy pilot variance ratios on identical paths, **not equal-walltime
speedup estimates**. The remaining 95% half-widths are 0.292/0.033 percentage
points for ordinary D1, versus 3.496/3.053pp for N=2. A bootstrap sensitivity
check gives broadly similar intervals but cannot account for unseen tails.
Thus N=2 remains the priority for additional evaluation. The report script
verifies that recomputed standard errors match the dashboard's stored intervals.

A read-only check of the production dashboard found update 3,165, about
27.4 seconds/update and 646 GiB free. No production settings or process changed.

### 07:35 UTC — direct reference matchup added

Ordinary D1 is already a weak discriminator for the source policy. The branch
will therefore also play **directly against frozen checkpoint 2580**, which is
available on this VM and needs no additional asset transfer. This supplements,
rather than replaces, the requested H152 and 2x2_50 panels; those two uploads
still await the separate approval requested after automatic review rejected them.

The fixed-policy prefix integrator uses each player's actual saved average rows.
It stops before either player needs an unsaved action row, or at the configured
time/depth/mass cutoff. All remaining probability stays in the sampled residual;
no matrix prediction replaces a game outcome. Conditional scoring retains exact
private-hand integration and the same fixed action/start-position controls.

Forty-eight exhaustive small-game cases, including truncated prefixes and exact
completion of retained tails, agree within 2.23e-16. A CPU check of the actual
checkpoint's first two plies found complementary terminal scores and identical
retained PBSs for the two scoring perspectives. No large opening was rebuilt.

After the +200 branch, the queue now scores source2580, N=2 and N=0 with 32
residual trajectories per seat, then tops N=2 up to 64 if time remains. The
source comparison is an independent pairwise test, not an exploitability value.

The halfway label audit passed 3,242 rows: maximum weighted zero-sum error
1.68e-7, mean local gap 0.000774, maximum local gap 0.00405. A separate cache
audit found 68 valid saved later plans (about 0.95 GiB), with no redundant
ancestor aliases. Source and branch scoring will reuse compatible saved plans.

### 08:05 UTC — complete labels and first full fit

All **6,411 labels** completed at 07:55 UTC. The complete audit found maximum
weighted zero-sum error 2.38e-7, mean local gap 0.000422 and maximum gap 0.00405.
These measure consistency of the truncated teacher game, not accuracy against
the full game.

The warm augmented fit took **416 seconds**. It fitted 53 eligible claims,
covering 95.63% of observed frontier visits, with 605 untouched validation
histories. Forty-four claims changed; the others retained their original bank.
Claim-frequency-weighted validation RMSE fell from **0.25297 to 0.21784
(13.89%)**. The actor head improved 14.91%, the other head 13.17%; the
half-uniform/half-posterior fitting metric improved 12.77%. This is not just an
improvement concentrated in one player head. Sixteen claims selected the final
8,000-step snapshot, so some may still benefit from fitting, but we prioritize
whole-policy testing before extending it.

Validation is used to select snapshots and reject worse claims, so these gains
are selection diagnostics, not an unbiased final test. The fresh-expert and
originals-only arms are still running. They will distinguish warm initialization
and augmentation effects before the branch is chosen.

![Continuation fitting on held-out histories](../../figures/pbs_six_frontier_fits_20261201.png)

### 08:17 UTC — all three fits complete; bank selected

| Training arm | Weighted validation RMSE | Reduction from original | Changed claims | Fit time |
|---|---:|---:|---:|---:|
| Original frozen bank | 0.252965 | — | — | — |
| Warm, augmented | **0.217840** | 13.885% | 44 | 6.94 min |
| Fresh experts, augmented | 0.217812 | 13.897% | 36 | 6.90 min |
| Warm, originals only | 0.218598 | 13.586% | 47 | 6.91 min |

The predeclared whole-bank selection rule retains **warm augmented**: neither
alternative is 2% better. Its selected model SHA256 is
`f57fc5c1df75c2389c382e83ac62ebfc95138d00904c2e24f17c49b42f7cee73`.

The useful distinction is that refitting on the new frontier data improves the
prediction diagnostic, while **augmentation adds little in this comparison**.
Warm augmented is only 0.35% lower RMSE than originals only. This does not show
that augmentation is generally useless: validation contains naturally reached
PBSs, not the perturbed ranges that an attacker may induce, and the dataset is
still modest. It does mean that tonight's evidence does not support claiming a
large augmentation benefit. Fresh experts also offer no meaningful aggregate
advantage over retaining the original experts.

Source N=2 scoring is now being extended to 64 conditional residual paths per
seat, followed by N=0. The optional branch will use the selected bank, preserve
checkpoint2580's regrets and accumulated averages, and add 200 updates. The
existing validation improvement clears its first gate; disk/time checks remain
immediately before launch.

The selected matrix, all 6,411 labeled PBSs, expanded inputs and fitting reports
are backed up locally in
`artifacts/pbs_six_frontier_20261201/backup/research_backup.tar.zst`.
The archive is **44,651,947 bytes (42.6 MiB)**, SHA256
`40f81a9d8ce9073b1b346e793ca36580e420eb02c44f056a158200da46d3dcde`.
Every one of its 6,422 data members was hash-verified against the embedded
manifest without extracting it. Large opening policies and checkpoints are
excluded. The source2580 checkpoint remains on the research VM.

The exact-prefix calculation also gives deterministic bounds for the specified
ordinary-D1 matchup: source P1 win rate is in [46.074%, 55.067%], and P2 in
[49.931%, 51.385%], even before sampling the residual. Thus its **ordinary-D1
gap is at most 3.995 percentage points** from the integrated terminal branches
alone (up to numerical integration tolerance). This bounds this particular
attacker's score, not true exploitability. The tighter statistical estimates
still need residual sampling, particularly for the min-raise-twice panel.

### 08:33 UTC — selected-bank integrity and size of the change

A CPU audit verifies that all selected payoffs are finite and within [-1,1],
and that the 25 unselected claims are bitwise identical to the original bank.
Some selected claims move substantially: deal-weighted payoff-entry RMS changes
reach 0.51 at claim15 and 0.50 at claim16; individual entries can flip across
almost the full [-1,1] interval. Latent-expert spread does not collapse there.

These are matrix-entry diagnostics, not value-prediction errors. The many
payoff entries are underidentified by the available hand-value targets, and
different latent games can yield similar predicted vectors. Consequently the
13.9% validation gain should not be described as a tiny policy perturbation.
The original bank/source remain preserved; the separate branch and independent
policy evaluation are the relevant test of this change.

### 08:36 UTC — source scoring complete; 200-update branch launched

All scores below are the source policy's win rates, with 95% intervals. Each
seat uses 64 conditional residual trajectories plus exact prefix integration.

| Attacker | Source as P1 | Source as P2 | Balanced |
|---|---:|---:|---:|
| Own D1 | 50.146% [49.923, 50.368] | 50.621% [50.595, 50.647] | 50.383% [50.271, 50.495] |
| Min-raise twice, then own D1 | 52.429% [49.737, 55.121] | 49.505% [48.192, 50.818] | 50.967% [49.469, 52.465] |

Ordinary D1 is saturated as a strength diagnostic here: its estimated gap is
**−0.767pp [−0.991, −0.542]**, which reflects attacker weakness rather than a
negative true exploitability. N=2 still has substantial uncertainty. In
particular its P2 score moved from 46.83% in the 16-path pilot to 49.51%, showing
why the earlier small sample should not be treated as a clear weakness.

On these same paths, action/start-position controls reduce variance versus
uncontrolled terminal scores by 8.1×/23.3× for N=0 and 1.65×/5.87× for N=2
(P1/P2 respectively). These are empirical variance ratios, not walltime gains.
The source top-ups took roughly 16 minutes for N=2 and four for N=0.

The branch gate passed with 221.7 GiB free and 5.15 hours remaining. It is
restoring immutable checkpoint2580 into the separate runtime, retaining both
regrets and averages, and will add200 updates with playable exports at+100/+200.
The new M bank is the only changed game definition; tree, solver settings and
later-play recipe remain fixed. Comparison with source2580 includes the effect
of these additional updates, so it will not isolate M changes from iteration
count. Production63415361 remains untouched.

### 08:44 UTC — branch healthy; independent prediction test reserved

The restored branch is advancing at approximately29 seconds/update. Its first
six updates completed with average count324/start2262, confirming continuation
of the saved averaging window. GPU utilization was99%; memory remained within
the checked limits. The first restore took roughly two minutes.

Because validation selected the fitted bank, a separate prediction test was
locked **after selection and before generating its labels**. It samples256
frontier visits (253 unique PBSs) from the expanded collection, excluding every
training/validation source history, donor history and previously labeled PBS.
14,697 of22,134 visits remain eligible. This is a conditional new-history test,
not an unbiased sample of the entire original frontier distribution. No fitting
or model selection will use it. If time remains after the main policy evaluation,
it will receive the same frozen training-selected teacher trees and512-update
labels, then compare only the already-selected bank with the original bank.
This extra check does not delay or modify the current branch.

At08:54 UTC, follow-up supervisor8192 was started in a wait on the primary
queue's exclusive lock. It can launch GPU work only after the primary branch
and evaluations finish successfully. Subject to remaining time, its order is:
independent253-PBS labeling/test, direct refit-versus-source top-up to128 residual
paths per seat, then source/refit N=2 top-ups to128. It checks the13:45UTC research
deadline before additional jobs. Completed labels and individual trajectories
are durable if a task reaches its allotted time. No extra policy training is
part of this follow-up.

### 09:05 UTC — a free historical control for opening behavior

The main production run already traversed updates2580–2780 with the original
matrices. Its read-only dashboard exposes those201 telemetry points, so they
provide a comparison without training another control. At matched update2616,
the original bank's current high-card opening probability was9.072%, versus
15.480% for the refitted bank. Played-average probabilities were9.425% versus
10.310%. Thus the matrix change has a visible effect beyond simply running
another36 updates. Hardware/recovery differences prevent claiming bitwise
experimental equivalence, and opening behavior does not measure strength.

![Matched-update opening behavior with original and refitted matrices](../../figures/pbs_six_frontier_opening_control_20261201.png)

The branch continues at roughly29s/update with no recorded memory-pressure
events. Production is untouched. This comparison is refreshed by
`scripts/compare_six_frontier_openings.py`, which reads the existing dashboard
and small local branch reports only.

### 09:11 UTC — where the prediction improvement comes from

For the selected warm bank, claim-frequency-weighted validation RMSE changes
from0.2611 to0.2250 at two-pair frontiers,0.2850 to0.2300 at trips, and0.2674
to0.2377 at full houses. These regions account for14.0%,22.9% and45.8% of
observed frontier visits respectively. Quads were already relatively easy
(0.0480 RMSE) and the warm fit barely changes them. The fresh-expert arm improves
quads substantially (0.0176), but is not better overall by the predeclared
selection threshold. We retain the selected warm bank and do not combine
per-claim winners after inspecting this breakdown.

The augmentation comparison is modest:0.21784 weighted validation RMSE with
augmentation versus0.21860 using originals alone. This supports collecting
current-policy frontier data and refitting, but does **not** establish a large
benefit from the particular same-claim range recombination scheme. Both
approaches still have substantial prediction error. The independent test and
whole-policy matches remain the important next checks.

### 09:30 UTC — first playable branch publication verified

Update2680 (+100) exported in40.55 seconds, with53.15 GiB of exact compressed
average sums. The CPU reader loaded it and validated17,220 opening/first-response
hand rows in1.31 seconds: all actions legal, probabilities finite/nonnegative,
maximum normalization error4.77e-7. No regret replay is required to play it.
It retains the418-update average starting after2262. The original2580 checkpoint
is still the protected resumable source; this branch publication is policy-only.

The played average opens high card12.002%, pair87.821%, other0.177%, compared
with source2580's9.505%,90.343%,0.152%. The high-card increase is spread across
several hand groups, rather than coming solely from hands holding a particular
number of sixes. The historical original-M trajectory at comparable updates
stays around9.5% high card. This is a material behavioral change; its value
remains to be established by evaluation after+200.

Research disk free is168.4 GiB after publication, sufficient for the next
publication and scoring. GPU updates continue near29s. The dashboard was
updated to show independent-test results when available and to keep the
training-label count separate from test labels. Monitor PID8405; production
unchanged. Exact-prefix support for H152/2x2_50 was prepared locally and passed
48 small exhaustive integration checks (maximum error2.22e-16), but actual
opponent loading/scoring still awaits the pending asset-transfer permission.

### 09:46 UTC — a cheap, separately testable precision improvement

Using only the existing64-path source pilots, fit two control coefficients:
one for the action correction, one for the exactly centered starting-frontier
baseline. Ridge regularization and a[-2,2] coefficient cap limit instability.
Four-fold pilot checks suggest little benefit in three seat/attacker panels,
but N=2 as P1 has a variance ratio0.632 versus the current coefficient-one
estimator (about20.5% narrower intervals if that gain generalizes). Its frozen
coefficients are0.438 for the action correction and1.032 for the start baseline.

This is only a pilot finding. Source/refit comparisons use common random numbers,
so even the refitted policy's first64 draws are **not independent** of this
source pilot. Validation will use only new indices64 onward. Primary published
scores remain unchanged at coefficients1/1. The frozen coefficients and timing
are saved locally in`frozen_control_pilot.json`; no GPU computation was needed.

### 09:55 UTC — secondary augmentation test locked before labels

The independent test will additionally score the already-fitted originals-only
bank. Its exact file hash and the comparison were recorded before any independent
test labels were generated. This needs one extra inexpensive matrix prediction
pass, with no extra search labels. It answers whether the tiny validation gain
from augmentation generalizes. It does not reopen policy/bank selection: the
warm augmented branch continues unchanged. Cached teacher availability, test
range validity, model identity and exclusion of all fitting source/donor
histories passed the CPU preflight.

### 10:17 UTC — +200 completed and evaluation started

The branch reached2780 and saved its second playable average. Training plus
the two publications took5,880.75 seconds after restoration (98.01 minutes).
The final export contains54.13 GiB of compressed average sums and took41.19
seconds. It has518 average updates, still starting after2262; no reset.
Source manifest identity was verified unchanged at completion. Both+100 and
+200 policies remain saved; the protected source remains fully resumable.

The CPU reader independently loaded the final publication and validated its
opening/first-response rows in1.25 seconds. The main queue moved directly to
exact opening integration against the original source policy. Research disk
has114.3 GiB free. Production63415361 is unchanged and still training.

![Opening changes through all200 refit updates against the historical original-M control](../../figures/pbs_six_frontier_opening_control_20261201.png)

![Rank-by-rank comparison at the matched final update](../../figures/pbs_six_frontier_opening_ranks_20261201.png)

### 10:22 UTC — distribution shift after the refit

A further32,768 CPU-only games under the new saved average produced3,066 actual
frontier visits (9.357% of games), versus8.443% in the source's262,144-game
collection. Games were clustered by128 trajectories per sampled private hand;
the summaries use cluster uncertainty rather than pretending all games are
independent. The two runs share a seed but consume random draws differently,
so the difference uses a conservative sum of standard-error bounds, not a
paired or independent-run assumption: +0.913pp, approximate95% interval
[+0.036,+1.790]. This remains a behavioral diagnostic, not a strength result.

The fitted claims cover95.04% of the new frontiers versus95.63% before.
The fraction of frontier visits at a history previously used in fitting falls
from33.60% to18.40%. Frontier latest-claim distributions differ by0.090 total
variation. Claims at or below the pair region rise from0.226% to0.881% of
frontiers, still a small fraction. Most remain at ply6 (2,974 visits), with92
at ply8. All new PBSs are saved separately for possible later reuse.

At matched update2780, high-card opening probability is15.878% in the current
iterate and13.495% in the played average, versus9.294% and9.554% on the
historical original-M run. Most of the increase is in high cards1–5; high6
stays similar or decreases slightly. We have not established that these
additional high-card openings are stronger or closer to equilibrium.

### 10:33 UTC — first complete policy comparison is tied

The refitted +200 policy against source2580 scores50.223% as P1
[49.864,50.582] and49.733% as P2 [49.393,50.072]. Balanced over seats:
**49.978% [49.731,50.225]**. Each seat has32 independent residual draws,
after exactly integrating about81.9%/84.2% of game probability inside the
opening. The two seat estimates use independent random streams. These are
fixed-policy head-to-head scores, not exploitability estimates.

Thus the14% reduction in target-prediction error and the increased high-card
opening frequency have not yet translated into a measurable playing gain.
The comparison took about11 minutes; its saved prefixes and later plans will
be reused for a128-path top-up. The queue has advanced to minraise2-D1, then
ordinary D1. Independent prediction labels and testing follow these panels.

### 11:00 UTC — prediction improvement survives an independent test

The selected bank was frozen before drawing256 additional PBSs (253 distinct),
excluding every training/validation source history and every augmentation donor
history. Fresh labels use the same frozen64k teacher trees and512 updates.
The test took about7 minutes including scoring; no model was fitted or selected
on these test labels.

| Frozen bank | Posterior-weighted RMSE | Reduction vs original, bootstrap95% interval |
|---|---:|---:|
| Original | 0.260019 | — |
| Selected warm augmented | 0.239912 | 7.73% [4.17%,11.58%] |
| Warm originals-only | 0.237000 | 8.85% [5.18%,12.85%] |

Augmentation versus originals-only has reduction−1.23% [−3.38%,+0.70%]:
the point estimate favors originals-only, but the difference is unresolved.
This does not justify changing the already-selected policy branch after seeing
the test. It does suggest spending future label budget on more genuine frontier
histories before assuming this recombination scheme is useful.

Both heads improve independently: actorRMSE0.24354→0.22072; other-player
RMSE0.27552→0.25768. The test is conditional on unseen histories from the saved
collection, not the full future-policy distribution. Bootstrap intervals cover
sampling these test positions, not systematic error in the search teacher.
Validation and test use different position distributions/weighting, so their
14% and7.7% reductions are not an apples-to-apples overfitting estimate.

![Independent prediction results and uncertainty](../../figures/pbs_six_frontier_holdout_20261201.png)

All initial branch panels have completed. OwnD1 is50.328% balanced
[50.173,50.483] at32 residual paths/seat; minraise2-D1 is50.142%
[48.818,51.466] at64/seat. No playing-strength gain is established.
The queue is now topping up the direct match to128/seat, then source/refit
minraise2-D1 to128/seat. Exact prefixes and cached later solves are reused.

The independent labels also passed a separate CPU numerical audit: maximum
weighted zero-sum error1.03e-7, mean local teacher gap0.000182, maximum0.001221,
finite bounded values, and immediate-CALL deviations within the solver gap.
Predicting exact immediate CALL alone has RMSE0.45304 on these same draws,
versus0.26002 for the original bank and0.23991 after refitting. The matrix game
therefore adds substantial predictive value beyond CALL, even though the
remaining error is large. Small local gaps establish convergence of the chosen
truncated teacher games; they do not eliminate bias from their frozen leaves
or prove the resulting deployed policy stronger.

### 11:13 UTC — richer scoring control did not beat the cheap one

A CPU-only test on the already-designated source N2/P1 pilot compared the
current starting-PBS control with solving the frozen2x2 continuation game at
that PBS. Computing64 such game values took0.13s at32 updates or0.35s at128.
The two solve budgets produced essentially identical variance results.

On identical four-fold splits, retuning the existing control gave variance
ratio0.680 versus coefficient-one scoring; replacing it with the game value
gave0.694, and adding the game value as a third feature gave0.685. The richer
baseline therefore adds no demonstrated benefit here. It was not adopted,
and no new GPU work or policy change was involved. The earlier frozen
coefficient pilot will still be checked on genuinely new residual draws.

### 11:20 UTC — fitting gains are larger on training than new histories

A read-only CPU pass scored all6,411 saved labels using256 inner game updates.
It took45.98 seconds on two low-priority threads while GPU evaluation continued.
Maximum per-claim validation-RMSE difference from the earlier GPU calculation
was3.85e-6. No fitting or policy changes were made.

To reduce distribution confounding, the following table uses **the same claim
frequency weights** for all three groups (59 common claims,99.986% of collected
frontier visits), with equal PBS weight within each claim:

| Data group | Original bank RMSE | Refitted bank RMSE |
|---|---:|---:|
| Original training PBSs | 0.25467 | 0.17992 |
| Augmented training PBSs | 0.20727 | 0.15183 |
| Untouched validation PBSs | 0.25435 | 0.22108 |

Original training and validation errors were almost equal before fitting, but
separate substantially afterward. This supports a generalization problem;
simply taking more fitting steps is not the obvious remedy. Augmented examples
also appear easier on average, even after matching the claim distribution.
Their good training fit is not evidence of better coverage of difficult real
positions. Histories/ranges still differ within each claim, so this table does
not isolate overfitting causally or prove augmentation harmful.

The training set contains2,215 originals and3,576 augmentations, plus620
untouched validation PBSs. Of these,605 validation PBSs belong to the53 claims
eligible for fitting; the others retain original matrices. The independent
test remains separate. A promising next data experiment would allocate more
of the label budget to distinct original frontier histories, rather than just
increasing optimization steps or the augmentation ratio.

### 11:28 UTC — larger direct matchup remains near even

The128-residual-path-per-seat comparison is complete:

| Refitted +200 policy versus source2580 | Win rate | 95% interval |
|---|---:|---:|
| As P1 | 50.180% | [50.000%,50.360%] |
| As P2 | 49.956% | [49.787%,50.125%] |
| Balanced | **50.068%** | **[49.944%,50.191%]** |

The displayed P1 lower bound rounds to50.000%; its unrounded value is49.99956%,
so this is not evidence that P1's win rate exceeds50%. The balanced result is
the relevant direct comparison and remains inconclusive for a small gain.
The first32-per-seat cohort took about11 minutes; adding96 per seat took
about27 minutes using the saved opening prefixes and later-plan caches.
The interval width halved, as expected from quadrupling the sample count.

This compares the requested refit-plus200-updates experiment with its saved
source2580, not a separately trained original-M2780 control. It cannot separate
the effect of those extra updates from changing M. The historical2780 telemetry
controls only the opening-behavior comparison. Further budget now goes to
minraise2-D1, whose residual uncertainty is much larger.

### 11:50 UTC — limits of the remaining evaluation shortcuts

The source minraise2-D1 top-up to128 residual draws per seat completed; the
matching refit top-up is running. Frozen control coefficients selected on the
first64 source draws did not reliably transfer to new draws: source P1 variance
was1.125 times the coefficient-one estimator on the next64. The primary
estimator remains unchanged. A good pilot variance result alone was insufficient.

A CPU-only audit classified every unexpanded exact-prefix node. For source
N2/P1,59.703% of total game probability requires a defender action query outside
the saved opening; only0.00465% is stopped solely by the six-ply integration
cap. For source N2/P2,37.886% requires an outside query and3.234% is stopped
solely by that depth cap. Refit figures are61.317%/0.00459% and36.933%/3.126%.
Thus increasing the exact-integration cap cannot remove most remaining work.
"Outside" includes D1 needing to inspect a counterfactual raise response outside
the opening, even before the realized game itself reaches a handoff.
All unexpanded mass remains in conditional sampling; none is discarded.

The requested H152/2x2_50 upload is still awaiting explicit approval after
automatic review rejected it. A safer split-compute fallback was considered:
keep H152 on the laptop, query only public histories on the VM. A preliminary
memory check found about0.1GiB available on this8GiB laptop, before loading the
full reference. The fallback was abandoned without loading the model or
starting local evaluation. No opponent assets were uploaded.

After the scoring top-ups, one bounded diagnostic compares64k-edge teacher
labels with256k-edge teachers at512/1024 updates on up to24 untouched positions
across six claim groups. Tree selection still uses training PBSs only. This is
a stratified sensitivity test, not a new fitting or policy-selection round;
it is capped at20 minutes and runs under the same exclusive GPU lock.

### 12:09 UTC — stronger teacher running after a bounded inspection fix

The optional 256k tree builder initially exceeded GPU memory in its final
inspection: it materialized full-tree values and best-response arrays even
though this diagnostic needs only the topology and root values. Production,
the source checkpoint, completed labels and evaluation records were unaffected.

A diagnostic-only root summary reuses the three solver work arrays and retains
only root best-response vectors. Against the original full inspection on the
same small engine state, maximum root-value difference was **0.0**. The retry
preserves the same eight training PBSs used for tree selection and the same
growth calculation; it does not lower the batch or alter the selection problem.
The first 263,364-edge teacher then ran at about 14.5GiB GPU memory for four
test PBSs. The supervisor now reports failures explicitly and supports a
deliberate retry without throwing away completed per-claim results.

After this diagnostic, the queue tests 512 draws from the refitted policy's
actual frontier collection, using the already-frozen matrices and original
teacher leaves. This measures prediction after the policy distribution changes;
it does not fit another model or select a winner on test data. Remaining time
then goes to N2 precision, with GPU work bounded to leave ten minutes before
the 13:45 UTC deadline for backup and reporting.

### 12:22 UTC — the larger-teacher check supports the cheaper labels

All six groups completed: 17 untouched PBSs in total. These were selected by
claim before inspecting stronger targets, with up to four available positions
per group. The smallest claim available in this unseen-history set was 21;
it does not test the rare earlier-claim positions. The new-policy distribution
test below includes earlier claims without excluding previously seen histories.

| Latest claim index | PBSs | Label change: 64k/512 → 256k/1024 | Original M error against larger teacher | Refit M error |
|---:|---:|---:|---:|---:|
| 21 | 4 | 0.00997 | 0.22292 | 0.22710 |
| 24 | 2 | 0.01501 | 0.24331 | 0.14986 |
| 25 | 2 | 0.00598 | 0.18863 | 0.16103 |
| 28 | 4 | 0.01896 | 0.27974 | 0.28982 |
| 40 | 1 | 0.00010 | 0.14597 | 0.06318 |
| 52 | 4 | 0.00029 | 0.31777 | 0.22593 |

All columns are posterior-weighted RMSE in utility units. Doubling updates
within the larger tree changes values by at most 0.00357 RMSE across these
groups. The edge budget is a cap: claim 52 saturates the configured growth
depth at 24,519 edges, so its two tree sizes are identical. Other larger trees
have about 263k edges. The same eight training PBSs select each tree.

The prediction gap is much larger than this measured teacher-budget drift.
This supports spending further effort on data/generalization rather than
automatically quadrupling every labeling solve. It does **not** establish that
the labels are accurate game values: both budgets share the original frozen
continuation leaves, and these 17 positions are a small stratified sample.

![Larger-teacher changes compared with remaining matrix prediction error](../../figures/pbs_six_frontier_teacher_20261201.png)

### 12:36 UTC — prediction gains persist on the new policy, mainly for the other head

Collected 512 IID draws from the refitted policy's 3,066 observed frontier
visits, giving 455 distinct PBSs. All claims were covered by the existing
teacher trees: no visits were excluded. Fresh labels took 837 seconds. These
use the actual new ranges, without augmentation or another fitting pass.

| Prediction error | Original M | Refitted M | Relative RMSE reduction, 95% bootstrap CI |
|---|---:|---:|---:|
| Both players, posterior weighted | 0.24304 | 0.23013 | **5.31% [2.16%, 8.54%]** |
| Acting player | 0.20523 | 0.20343 | 0.88% [−1.37%, 3.06%] |
| Other player | 0.27572 | 0.25405 | **7.86% [3.47%, 12.20%]** |

The gain survives a policy-induced distribution change, but is concentrated in
the nonacting player's head. Better overall prediction is therefore not strong
evidence that the action choices have become better. This is consistent with
the nearly tied direct match, without establishing its cause.

The originals-only fit scores 0.22525 on the same data, a 7.32% reduction
[3.63%, 10.96%] from the original bank. Augmentation is 2.17% worse by point
estimate, with an interval spanning no difference [−0.48%, 4.79% worse].
There is still **no demonstrated augmentation benefit**. This secondary
comparison does not change the selected bank or the already-built policy.

Numerical audit: maximum weighted zero-sum error 1.30e-7; mean local teacher
gap 0.000340, maximum 0.003618. Immediate-CALL-only RMSE is 0.45654.
Intervals cover test sampling conditional on the empirical frontier collection,
not uncertainty in that collection or shared teacher-leaf bias. Histories may
overlap training; this test addresses changed ranges and actual new-policy
usage. The earlier unseen-history test addresses a different question.

![Prediction after the refitted policy changes its frontier distribution](../../figures/pbs_six_frontier_refit_distribution_20261201.png)

### 12:58 UTC — the remaining evaluation bottleneck is independent later solves

The exact opening integration, hand integration and durable plan caches are
working, but the code review found an important distinction: trajectory scoring
is batched, while `RegularizedPolicy.block()` builds each independent adaptive
later solve serially. Increasing the outer game batch alone does not batch
these different trees. Label teachers use a separate engine with shared tree
topology and genuinely batched independent ranges.

At this point the source cache contains 461 unique later solves, totaling 4,915
recorded cold-build seconds; the refit cache has 357, totaling 3,760 seconds.
The median is about 12.8 seconds in both. Most two-pair/trips solves contain
about 66–67k edges and take 13–14 seconds; small quads solves take under a second.
These totals span several panels and top-ups; they are not per-panel wall times.
Reused plans do not pay this cost again.

A bounded final benchmark will compare the same eight representative first
handoff solves serially versus two independent GPU workers, after scoring
releases the GPU lock. Each worker warms up first. Identical tree topology,
root policy and root values will be checked. This changes no deployed policy
or evaluation estimator. A more substantial future optimization would batch
different adaptive trees directly, rather than sharing one selected topology
and thereby changing the policy.

### 13:08 UTC — two workers give only a small speedup

The benchmark completed: **107.49 seconds serially versus 102.64 seconds with
two independent GPU workers**, a 1.047× speedup. Each worker warmed up before
timing; the same eight anchors, solve settings and trees were used. All tree
masks matched, and maximum root-policy/root-value difference was exactly zero.
The serial worker's peak allocated GPU memory was 2.46GiB.

Two workers are not a useful substitute for batching these solves inside one
engine. This implementation was **not adopted** into evaluation. The benchmark
does not measure every possible concurrency configuration or prove that a
shared-context implementation cannot help; it rules out a large gain from this
simple two-process arrangement on the measured workload.

### 13:20 UTC — completed score precision and preservation

Both minraise2-D1 panels finished at 192 residual paths per seat. The direct
match remains at 128 per seat. All completed records and exact prefixes are
retained, so later top-ups need not rebuild them.

Empirical bootstrap intervals closely match the primary normal intervals:
the direct balanced match gives [49.945%,50.193%] by bootstrap versus
[49.944%,50.191%] by the primary estimator. For source N2 the corresponding
bootstrap interval is [50.498%,52.002%]. Removing any single residual observation
changes a seat estimate by at most 0.256 pp for source N2, 0.210 pp for refit N2,
or 0.037 pp for the direct match. The smaller refit ordinary-D1 sample is more
concentrated: one observation contributes about 45.5% of one seat's empirical
variance. Bootstrap agreement cannot protect against unseen tails or weak
attackers; no estimator or model was changed after this audit.

The refit branch has **playable average exports at 2680 and 2780**, not a new
resumable regret checkpoint. Recreating its final regrets would require the
protected source2580 and another 200 updates with the saved selected bank.
Source2580 remains fully resumable; main production's own rolling checkpoints
are separate and unchanged. The compact laptop backup does not include either
the 176GB source checkpoint or the roughly 54GiB final playable opening.

The research archive includes all fitting banks, original environment, labeled
PBSs, held-out tests, exact evaluation prefixes and records, frozen branch code,
current study code, reports and logs. Exact-prefix range lists account for most
of its 3.24GB raw contents, but lossless compression reduces the full transfer
to about 501MiB. Verification reads archive members sequentially, without
extracting their tensors or using unbounded SFTP prefetch on the laptop.

### 13:35 UTC — final backup verified; research GPU idle

The final archive downloaded successfully and all **11,942 data/code/report
members** passed their recorded size and SHA256 checks. There is one additional
archive member containing the manifest itself. Local archive:
`artifacts/pbs_six_frontier_20261201/backup/research_backup_final.tar.zst`;
receipt: `backup/verified_final.json` in the same study directory.

- Compressed bytes: 525,426,775 (501.09MiB).
- Raw member bytes including manifest: 3,241,270,250.
- Archive SHA256: `70a80a8de7b2d6c31fb86ffcc0dc99c14ed640fa67d03fecd686674a0f224cf9`.
- Source-manifest SHA256 remains
  `714a10b426f3b4c2f471b23544aff987d48be1f54351d65aab62b23efbb02f01`.

No scoring/training/benchmark worker remains on the research GPU; the read-only
dashboard remains running and returned HTTP200 with all five completed score
panels. Unused per-PBS diagnostic arrays were removed from its API response,
reducing the payload to about138kB; all original diagnostics remain on disk.
All figures above were regenerated from final scores and visually checked.

Permission to stop this idle rental while retaining its disk was requested
after verification. It has not been stopped or destroyed. The H152/2x2_50
asset-upload approval remains separate and pending; those two requested
matchups were not run. Production63415361 continues with its original matrices.

## 13:50 UTC — authorized completion of the two reference panels

The user resolved the two approvals explicitly: upload H152 and 2x2_50,
finish both matchups, then stop research63261329 retaining its disk. Production
63415361 remains unchanged. This extends only the missing evaluation work
beyond the original ten-hour research window; no new fitting/training is queued.

Prepared assets total3,980,667,618 bytes and are streamed to the VM, with
SHA256 verification before use. The reference is still **source2580**, using its
original frozen matrices and average2263–2580, not the refit branch or current
production. Adapter checks cover finite, legal, normalized actions and batched
versus individual-row agreement. Exact prefix integration retains every
unexpanded branch; fixed matrix action controls and the centered start baseline
reduce variance in the residual trajectories. Score32 per seat for both panels
first, then top up both to128. These are fixed head-to-head scores, not
exploitability measurements. Durable plan caches avoid repeating local solves.

After both panels complete, download and verify the additional scores/records
before stopping the research rental. Its source checkpoint and large playable
branches stay on retained remote disk; the verified501MiB laptop backup alone
is not a replacement for those large policy artifacts.

### 13:56 UTC — transfer verified; preflight deployment fix

All17 assets passed their expectedSHA256 after474s (3.98GB). The first queue
attempt stopped before scoring because the previously prepared reference adapter
had not yet been uploaded. Supplied `six_frontier_references.py` and its matching
`exact_six_frontier.py`, then resumed the same queue. No games or source progress
were lost. The policy adapter checks still run before scoring.

### Reference-match methods and checks

The post-upload gate passed for both policies: finite and normalized action
rows, zero illegal-action mass, and **0.0** maximum difference between batched
and individual queries. H152 loading/checking took1.81s; 2x2_50 took5.95s.
The existing exact-prefix evaluator was already checked against exhaustive
small games and source-checkpoint complementary-seat arithmetic. The first
H15232/seat cohort is51.629% balanced[50.937,52.320]; this is an interim value,
not the final128/seat result. The 2x2_50 panel additionally needs both sides'
late local solves; these are saved and reused by top-ups. No opening is rebuilt.

### 14:32 UTC — H152 complete at128 residual trajectories per seat

Source2580 wins51.441% [51.121,51.760] as P1 and51.295% [50.741,51.850]
as P2; balanced51.368% [51.048,51.688]. This supports a fixed-opponent advantage
against H152 in both seats. It does not measure exploitability. Exact opening
integration accounts for80.655% /59.192% of terminal mass in the two seats;
all remaining mass is sampled, with hand integration and control variates.

The 2x2_50 pilot finished at32/seat:50.045% balanced[49.722,50.368]. Its
128/seat top-up is now the only queued GPU work. A laptop completion guard
verifies all512 final residual records, the downloaded report hash, the source
manifest hash and GPU idleness before stopping63261329 (never destroying it).
Production63415361 is explicitly excluded from that action.

### 15:17 UTC — reference panels finished, verified, research VM stopped

Both panels reached 128 residual trajectories per seat. The complete queue,
including checks, prefix integration and both pilot/top-up rounds, took
4,730.5 seconds (78.8 minutes), after the 7.9-minute asset upload. The fixed
six-ply source is better against H152 here, but remains statistically
indistinguishable from 2x2_50 at a balanced 95% half-width of 0.152 pp.

![Frozen six-ply policy against H152 and 2x2_50, with individual-seat and balanced confidence intervals](../../figures/pbs_six_frontier_references_20261201.png)

| Opponent | Source as P1 | Source as P2 | Balanced, 95% CI | Balanced bootstrap 95% CI |
|---|---:|---:|---:|---:|
| H152 | 51.441% [51.121,51.760] | 51.295% [50.741,51.850] | 51.368% [51.048,51.688] | [51.059,51.678] |
| 2x2_50 | 50.189% [49.990,50.388] | 49.964% [49.735,50.193] | 50.077% [49.925,50.228] | [49.928,50.232] |

Bootstrap resampling agrees closely with the normal intervals. The largest
single-observation leave-one-out change, across either seat, is 0.066 pp for
H152 and 0.027 pp for 2x2_50. This is an empirical interval check, not protection
against unseen tails or a measure of true exploitability. For 2x2_50 the exact
prefix covers 80.104% / 70.972% of terminal mass; none of the residual mass is
discarded. The source's P1 lower bound against 2x2_50 is 49.98967% before rounding.

The upload's 17 file hashes passed. All 512 new residual records, the final
reports, interval audit, queue log and plot are on the laptop. The report archive
is 839,409 bytes across 2,001 files, SHA256:
`a8915b3ce0c60f5466df9f72b30321d6abf10059669bfa1d8b4234cbe2e6a054`.
The protected source manifest remains
`714a10b426f3b4c2f471b23544aff987d48be1f54351d65aab62b23efbb02f01`.
Receipts are `reference_shutdown_backup_verified.json` and
`reference_finish_status.json` under `artifacts/pbs_six_frontier_20261201/`.

After verifying the backup and GPU idleness, the guard stopped 63261329.
Vast confirmed **exited / intended stopped** at 15:17:09 UTC, with disk retained.
The large source checkpoint, playable refit policies, and reference caches remain
there; the small laptop archives do not replace those large policy artifacts.
Production 63415361 was independently confirmed **running / intended running**.
Its read-only 15:04 telemetry showed update 4251, 27.45 s/update and 634.6 GiB free.
No further research jobs are queued, and production has not been altered.
