# Prioritising the opening's actual neural frontier

## Question

Does B12 need more weight on its existing ply-4 data, or fresh supervision at
the PBSs its opening search actually queries? The opening expands four public
actions. Its nonterminal neural inputs are therefore at **public ply 4**;
internal plies 1–3 need no standalone value targets for this search contract.

This is a finite study on GPU B (58333403), authorised for roughly one hour.
The B12 production learner stays paused; GPU A stays stopped with its disk.
No policy is promoted on the basis of this study's regression metrics alone.

## Measured starting point

The complete retained B12 replay has 118,675 PBS examples:

| Public ply | Ordinary targets | Extra query targets | Total |
|---|---:|---:|---:|
| 0 | 12 | 0 | 12 |
| 4 | 22,049 | 2,054 | 24,103 |
| 6 | 4,625 | 49,003 | 53,628 |
| 8 | 628 | 32,839 | 33,467 |
| 10+ | 54 | 7,411 | 7,465 |

Only 2.25% of the extra query targets are at ply 4. Ordinary targets partially
compensate, but mostly represent sampled trajectory PBSs, rather than the
opening solver's full range of queried beliefs. Counts are retained rows,
including validation, not unique histories or fitting probabilities.

## Data and teacher

1. Freeze the original B12 network and run a fresh four-ply opening for 1,024
   updates, refresh4. Capture actual neural queries at 128 refresh times, in
   both alternating phases, with uniform-frontier and reach-based sampling.
2. Preserve full query histories, ranges, iteration, phase and sampling kind.
   Every captured query must have public ply 4. No arbitrary ply-1/2/3 labels.
3. Select up to 2,048 candidates, balancing sampling kind and four latest-claim
   cost bands. Prefer distinct public histories before repeats. Bands are only
   a compute/coverage allocation within ply 4, not a substitute for public ply.
4. Reserve up to 250 seconds per cost band for teachers:
   - at most 12 raises left: complete terminal CFR+, 512 updates;
   - 13–24 raises left: full four-ply neural teacher, 1,024 updates;
   - more: B's hybrid-guided selective 2+2 teacher, 1,024 updates.
5. Compare a small held-out panel with four times the teacher updates. This
   measures target sensitivity; a longer neural-backed solve is **not** an
   equilibrium oracle. Terminal teachers additionally report exact local gaps.

All study arithmetic uses `highest` float32 matmul; terminal graph creation and
scoring also enforce this setting. This avoids the demonstrated TF32 terminal
certificate failure. It does not resolve all previously observed sensitivity
of neural-backed CFR-AVG. Production search defaults remain unchanged.

The opening uses 1,024 rather than production's 4,096 updates to keep the study
finite. Capture iterations are recorded; distribution transfer to the longer
production opening remains a limitation.

## Matched fitting comparison

Every arm starts from the same B12 weights and persistent Adam state. Use the
existing architecture, CALL-residual outputs, belief-weighted Huber loss,
counterfactual hand-weight floor 0.1, LR 1e-4, batch 1,024, up to 3,000 updates.
Run two fitting seeds. Root-ply-0 examples have no fitting weight in any arm.

| Arm | Training data allocation |
|---|---|
| Historical refit | Existing replay with existing age/count weighting, excluding ply 0 |
| Historical ply-4 boost | Existing replay, increased ply-4 weight |
| Fresh ply-4 | 50% existing replay, 50% new ply-4 targets |

The boosted arm has **exactly the same total ply-4 training probability** as
the fresh arm. Thus differences between them reflect target/data changes,
not simply more attention to that ply.

Whole public histories are assigned deterministically to training (6/8),
checkpoint-selection calibration (1/8), and final testing (1/8). The final
test is never passed to the fitter. All arms use the same calibration objective:
50% historical data and 50% new targets, with explicit cost-band/kind balancing.
Original B12 may already have seen historical test rows; fresh PBSs/targets are
the principal generalisation test. Do not call this cold unseen-game testing.

Report fresh test RMSE by player, claim-cost band, sampling kind, and tail
errors; CALL-floor violations; and historical ply-4/6/8 errors to detect
forgetting. Save per-row errors for paired comparisons. Regression against a
frozen approximate teacher cannot establish lower whole-game exploitability.

## Correctness and operational checks

- GPU idle, production learner paused, 75 GiB free before launch.
- Exclusive `artifacts/pbs_dual_gpu.lock` for each GPU job.
- Two allocation tests pass: matched training mass/common calibration and
  public-history consistency. A local pytest-cache permission warning does not
  affect these test results.
- Captured queries assert ply 4; teachers reject nonfinite/unbounded targets.
- All intermediate labels saved after each teacher batch. Fits save compact
  candidate networks; production checkpoint and replay are never overwritten.
- Source: `scripts/study_pbs_ply4_supervision.py`,
  `scripts/fit_pbs_ply4_study.py`, `scripts/pbs_ply4_study_analysis.py`.
- Remote artifacts: `artifacts/pbs_ply4_study_20261114/`.

## Results

### First comparison: complete, no accepted update

The opening took 496.7 seconds and captured 16,384 queries (8,192 uniform,
8,192 reach-based). All are at public ply 4. The bounded teachers labelled
953: 129 at latest index <23, 161 at 23–44, 151 at 45–55, and 512 at 56+.
The four groups consumed 262.9 / 265.4 / 254.2 / 61.5 seconds respectively;
soft budgets may overrun by one batch. All data preparation and the following
teacher checks took 1,498.4 seconds, about 25 minutes.

Fresh examples split into 708 training, 118 checkpoint-selection calibration,
and 127 final test rows. The retained historical rows are also separated by
public history. Historical replay alone allocates 17.14% of fitting probability
to ply 4 after excluding ply 0. Both interventions allocate **58.57%** to ply 4.

**Every arm, in both seeds, selected update 0.** Each attempted 1,000 updates
before the existing patience rule stopped it. Six fits together took 52.6
seconds. Thus the saved candidates are exactly B12; it would be misleading to
claim any policy improvement from them.

The common calibration RMSE started at 0.09085. Fresh-target fitting did improve
its low-claim portion (one seed: 0.08365 to 0.07281), but worsened the other
portions enough that the overall score rose to 0.09424. This is a trade-off,
not a failure of the optimizer to update weights. On the untouched fresh test,
B12 RMSE was 0.11797: P1 0.06592, P2 0.15326. Teacher CALL shortfall was 0.00131
versus the network's 0.00872, under the existing hand weights.

| Small teacher check | Rows | 1,024 to 4,096 target RMSE change |
|---|---:|---:|
| Latest index 11, selective neural | 2 | 0.03203 |
| Latest index 41, selective neural | 3 | 0.00861 |
| Latest index 55, full four-ply neural | 4 | 0.00179 |
| Latest index 56, terminal (512 to 2,048) | 4 | 0.00147 |

The early teacher movement is material; more updates are not proven to be a
better oracle, but a weak target-budget explanation should be checked before
rejecting the supervision idea.

### Bounded follow-up

Within the same authorised study, upgrade the **same 129 low-claim inputs**
to 4,096 teacher updates. Preserve the other 824 labels and all original files.
Then screen LR 1e-5 / 3e-5, fresh-data share 20% / 50%, and Huber / MSE, with
two fitting seeds, at most 1,500 updates and checks every 50. This distinguishes
small useful updates from overshooting before the original 200-step check.
Calibration, final-test histories and the historical-data guard stay fixed.
These adaptive follow-ups are exploratory, not independent confirmatory tests.

Also separate teacher drift and network error into posterior-only hand weights
and counterfactual weights. Large error on low-probability hands should not be
confused with large on-policy error, but it cannot simply be discarded because
counterfactual values are used by search. Check fitting-versus-search inference
on these real PBSs as an implementation gate.

Follow-up outputs: `artifacts/pbs_ply4_study_20261114/strong_early/`.

### Follow-up results: complete, still no accepted update

The 129 upgraded teachers took 1,029.8 seconds (17.2 minutes). Their values
moved by **0.03450 RMSE** relative to 1,024 updates. This is material compared
with the network's error on these same low-claim positions; it does not prove
that the longer, neural-backed solve is correct or converged.

All **16** gentler fits also selected update 0. Together they took 133.5 seconds.
Across both fitting stages, 22 candidate fits were attempted and **none was
promoted**. This rules out an immediate win from these particular warm refits;
it does not rule out better supervision with more diverse examples, better
teachers, or a revised representation. Only 708 fresh rows were used to train.

On the 127 fresh final-test positions, using the upgraded labels:

| Hand weighting | P1 network RMSE | P2 network RMSE |
|---|---:|---:|
| Actual blocker-corrected posterior | 0.06518 | 0.14717 |
| Production: 90% posterior + 10% counterfactual coverage | 0.06583 | 0.15304 |
| Counterfactual coverage only | 0.07138 | 0.19818 |

P2 errors are substantial even under the actual posterior. They cannot be
explained solely by difficult hands with almost no probability. Counterfactual
accuracy still matters for search, so the final row is not disposable.

The inference audit found **zero** difference between direct network inference
and cached fitting features. Grouped search counterfactual values differed by
at most **1.60e-10**. This checks the serving paths on these inputs; it does not
resolve the separately documented sensitivity of long neural-backed CFR-AVG
solves. Complete-terminal teachers have small aggregate local gaps, which do
not certify every low-probability hand's conditional value.

### One action followed by forced CALL: cheap baseline screen

During the study the user suggested a more informative P2 baseline. Every PBS
here is P1-to-act. The current baseline is P1 CALLing the existing claim. The
alternative is:

1. P1 chooses CALL or a legal raise using its own hand and the public beliefs.
2. If P1 raises, P2 CALLs that raise with probability one.
3. Compute both players' conditional values from this same policy pair.

This is a fully enumerated shallow calculation, with no rollout noise or CFR
iterations. For a P1 action policy `pi(a|x)`, deal compatibility `D(x,y)` and
reach factors `r1(x), r2(y)`, the P2 baseline for hand `y` is

`b2(y) = sum_x D(x,y) r1(x) sum_a pi(a|x) u2(x,y,a) / sum_x D(x,y) r1(x)`.

When `a` is CALL the game ends on the existing claim; otherwise P2 CALLs `a`.
P1's action cannot depend on P2's actual hand. Its best action against forced
CALL is selected using the blocker-corrected opponent distribution conditional
on P1's own hand. P2's head is then evaluated under that same action mapping.

| Prediction / baseline | P1 test RMSE | P2 test RMSE |
|---|---:|---:|
| Immediate CALL baseline | 0.17551 | 0.33915 |
| Uniform legal action, then CALL | 1.21962 | 1.21231 |
| Best action against forced CALL, using deal prior | 0.17774 | 0.32021 |
| Best action against forced CALL, using current PBS | 0.18817 | 0.29010 |
| CALL / current-PBS best-action mixture | **0.10149** | **0.17793** |
| Existing B12 network, including its learned correction | **0.06583** | **0.15304** |

These use production hand weights and the same 127 final-test positions.
The mixture's **0.51480** coefficient was fitted on the separate 118 calibration
positions, minimizing combined P1/P2 squared error; it was not chosen on the
test rows. A single coefficient applies to both heads and all hands. It is an
exploratory baseline screen, not a trained residual-network comparison.

Current-PBS best-action baseline evaluation took **12.6 ms for 953 positions**
on GPU B, after warm-up, averaged over five batches. Grouped operations enumerate
legal actions and hand pairs. That is about 13 microseconds per position at this
batching scale, **not** a single-position latency or full-solver speed estimate.
Uniform/prior-based variants took 11.9/14.2 ms. Fresh range contractions must be
recomputed when beliefs change; truth/payoff matrices can be reused.

The improvement makes this worth testing as an input or residual offset.
Forced CALL also gives P1 an unrealistically passive opponent, explaining why
the strongest one-action policy can overshoot. The mixture partially corrects
that bias. Better raw baseline error is not proof of easier residual learning
or stronger play. No production baseline changed.

Checks: legal own-hand action selection; direct joint-payoff-matrix agreement;
conditional-value bounds; and zero-sum consistency under the same joint belief.
The diagnostic's first zero-sum assertion divided a global maximum by a different
row's minimum reach mass; corrected it to normalize **each row** before taking
the maximum. This was a diagnostic-check issue, not a production solver change.
Script: `scripts/probe_pbs_one_action_baseline.py`.

### Interpretation and next decision

1. **Direct more supervision to actual opening leaves.** Only 2.25% of old extra
   queries were at ply 4. This study verified collection there, but 708 new
   training rows are not enough to infer the result of a large revised run.
2. **Teacher quality remains a bottleneck.** More updates moved early labels
   substantially. Do not conflate fitting a moving approximate teacher with
   approaching the true continuation value.
3. **More fitting alone did not help in this screen.** We tested old data, old
   ply-4 reweighting, fresh targets, lower learning rates, and two losses.
   The checkpoint selector correctly retained B12.
4. **The one-action baseline is a cheap concrete candidate.** Next compare
   learned corrections with matched data and fitting budgets, retaining CALL
   information and refreshing belief-dependent baseline values correctly.
5. **Numerical work remains unfinished.** Serving-path parity passes; the earlier
   long-search sensitivity is still a gate before promoting a new recipe.

All finite GPU jobs have finished. B12 remains paused and unchanged; GPU A
remains stopped with its disk retained. No new indefinite run, deletion, or
whole-game evaluation was launched. Small results were downloaded and verified;
full datasets and diagnostic model files remain on GPU B.

Compact results archive: `artifacts/pbs_ply4_study_20261114/final_results.tar.gz`
(about 56 KiB), SHA256
`149f961f389b234835e959106d5b6d2f43613c04bd5547f5ef6e5c6f9d80cffd`.

![Ply-4 supervision and one-action baseline results](../../figures/pbs_ply4_supervision_final_20261114.png)

Follow-up: the [matched cold fitting comparison](2026-11-14_19-17-24_half_call_baseline_matched_fitting.md)
with fixed alpha0.5 is complete. It improves fresh ply4 RMSE15.8% versus the
matched CALL-offset model, with improvements in both seeds and later plies.
This tests learned corrections; whole-game strength remains untested.
