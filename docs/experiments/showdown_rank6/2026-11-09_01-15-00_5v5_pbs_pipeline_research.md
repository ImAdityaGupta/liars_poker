# 5v5 PBS: data, fitting, representation and search audit

Started 9 November 2026, approximately 01:04 UTC. Research VM 58333403 only.
The user authorized approximately eight hours of autonomous research, useful
2–20 minute diagnostics, and a longer training run if the evidence justifies it.
The separate hybrid training VM is unchanged.

**Current status, 09:12 UTC:** the first segment finished normally at round14
after6h11min active time. Round15 is now collecting; the user requested
continuation, so the budget is extended to12 active hours total. Dashboard:
[18810](http://localhost:18810). All numbers below concern 5v5, six ranks.

The final first-segment score is **49.056% [48.490, 49.622]** balanced wins
against hybrid74k. Value prediction improved, but there is no convincing
playing-strength gain over the previous run. See the final section for results.

![Fitting, paired play, label drift and batch tuning](../../figures/pbs55_pipeline_20261109.png)

## Starting evidence

The fresh-data run finished at round 43: 379,513 generated labels, 200,000 replay
rows, and 159,006 internal-query labels. At 4,096 search updates and refresh 4,
its independent 1,024-trajectories-per-seat match against frozen hybrid 74k was
48.9091% balanced wins [48.4907, 49.3275]. This is a head-to-head score, not
exploitability. It has not convincingly surpassed the older round-49 agent.

Its last fit retained step 6,000 of 6,000. Equal-row, belief-weighted training
RMSE was 0.1469 / 0.2054 for the two heads; validation was 0.1623 / 0.2274.
Fitting used only 5.44% of training time. Only 3,577 old rows were relabelled.
These observations justify checking the labels and optimization before spending
another night collecting more of the same data.

## Questions and decision rules

1. **Pipeline:** Are labels finite, bounded and zero-sum? Are repeated PBSs given
   conflicting labels? Which ages, stages, sources and hand supports receive the
   fitting mass? Does hard clipping suppress gradients? Are validation groups
   really disjoint?
2. **Fitting:** Can a model fit a small frozen set accurately? Does more fitting
   or a different learning rate improve genuinely held-out groups, rather than
   only training error? Separate frozen-label error from game-value accuracy.
3. **Representation:** Compare the current 616 inputs with inexpensive additional
   range transforms, blocker-corrected full marginals and exact immediate-CALL
   values. Use the same frozen train/validation split and comparable fitting.
4. **Targets:** On a small stratified set of actual PBSs, distinguish old-label
   drift, finite-search effects and depth effects. No hybrid policy supplies
   training labels.
5. **Algorithm:** Consider average-belief leaf queries and selective deeper
   teachers only with an explicit value/averaging contract. A change to the
   network input is not by itself a valid implementation of CFR-AVG.

Do not infer strength from random-leaf RMSE alone. Promote only a small number of
promising changes to fresh whole-game evaluation. Preserve old policies, replay,
logs and results. Record failed ideas as well as successful ones.

## Execution log

- 01:08 UTC: verified research GPU idle, only its monitor active, about 90 GB
  free. Completed run retained. Beginning a read-only replay/model audit.

Results will be appended here as the diagnostics complete.

## Replay audit and first fitting screen

Audit artifact: `artifacts/pbs55_pipeline_20261109/audit.json` on the research VM;
small local copy `artifacts/pbs55_pipeline_audit_20261109.json`.

- All 200,000 rows finite; targets bounded. Label zero-sum residual has mean
  absolute 0.0000166 and maximum 0.000548, consistent with small numerical error.
- 193,708 distinct canonical PBS groups (beliefs rounded to six decimals).
  **Zero train/validation group overlap.** Identical-input label conflicts imply
  only about 0.0195/0.0203 irreducible RMSE under the current sampling weights;
  they cannot explain most of the observed fitting error.
- Queries are 83,073 rows and 37.1% of fitting mass. Their P2 RMSE is 0.2228,
  versus 0.1566 on self-play rows. The P2 counterfactual component is particularly
  poor: 0.4377 on queries and 0.5040 in late positions. These figures use different
  weights from the overall validation RMSE; do not compare them as identical metrics.
- About 26.6% of weighted output coordinates are clipped before final zero-sum
  correction; 59.1% in late states. This alone does not prove a defect—many true
  values are near the payoff limits. A smooth-head comparison tests that hypothesis.
- The logged `fresh` RMSE in the old fitter meant the entire buffer when passed
  one concatenated dictionary. **Reporting bug only:** actual row sampling and
  holdout selection were correct. Added an explicit fresh-row mask for new fits.

Frozen dataset, same group split and sampling weights; each cold fit gets 16,000
updates, batch 1,024, Adam 3e-4, Huber beta 0.1. Each takes about 103–113 seconds.
Warm fits retain the round43 model and Adam state; their comparison has a different
training history. Early stopping can retain the original warm model.

| Frozen-data fit | Held-out RMSE | Query P2 RMSE | Selected fitting updates |
|---|---:|---:|---:|
| Round43 original | 0.18291 | 0.22278 | — |
| Warm extra Huber, LR 3e-5 | 0.18291 | 0.22278 | 0 |
| Warm extra Huber, LR 3e-4 | 0.18291 | 0.22278 | 0 |
| Warm squared-error, LR 1e-4 | 0.17448 | 0.19318 | 15,500 |
| Cold original 616 inputs | 0.19808 | 0.22093 | 16,000 |
| Cold + square-root factors | 0.19587 | 0.21126 | 16,000 |
| Cold + exact immediate-CALL values | **0.14212** | **0.14000** | 16,000 |
| Cold + CALL, square roots, full marginals | **0.13713** | **0.12945** | 16,000 |
| Same added inputs, smooth bounded head | 0.14312 | 0.14081 | 16,000 |

The main result so far is representation: exact CALL features cut matched cold-fit
RMSE by 28%; the combined inputs cut it by 31%. Smooth saturation does not improve
this screen, so heavy clipping is not sufficient evidence that clipping is the
main problem. These are errors against saved approximate labels, **not** proof of
better equilibrium values or better whole-game play.

Follow-up: test a residual parameterization initialized to exact CALL, benchmark
the feature path inside real searches, and compare old labels to fresh/deeper
teachers at stratified held-out PBSs. CALL computation groups by public claim to
avoid allocating a payoff matrix separately for every leaf. CPU tests cover both
seats, blocker weighting, zero-sum/bounds, and agreement with the ordinary solver.

## CFR-AVG consideration

The [ReBeL paper, Appendix I](https://arxiv.org/html/2007.13544v2#A9) motivates
average-belief inputs because current-iterate beliefs can remain widely dispersed
even after the average strategy stabilizes. Its practical implementation uses a
finite difference of accumulated value estimates; the authors explicitly leave
its general depth-limited guarantee open. A port must apply that difference to
counterfactual values, with compatible-hand masses included, and consistently
change belief propagation. Feeding average ranges into our current solver alone
would not implement that method. The released Liar's Dice
[solver](https://github.com/facebookresearch/rebel/blob/main/csrc/liars_dice/subgame_solving.cc)
uses current strategies for both leaf queries and belief propagation; it is not a
ready-made CFR-AVG implementation to copy.

## Completed follow-ups, approximately 02:10 UTC

### Representation is useful; old-label RMSE is insufficient

The best cold fit used all added features and a residual initialized to exact
CALL: RMSE **0.13456**. A warm start preserving the old network before fitting
the extra inputs reached **0.16559**, versus the original **0.18291**. The warm
transfer copies every old layer, inserts zero columns for new first-layer inputs,
and then fits; the input-shape change requires a new Adam state. Subsequent
learning retains that Adam state.

All-feature inputs have 2,092 numbers: original 616, two square-root likelihood
vectors, two blocker-corrected full posterior vectors, and two conditional exact
CALL vectors. The complete likelihood factors remain present: these are not
lossy marginal-only PBSs. CALL features are values of an available action, not
labels saying that CALL must be selected. No hybrid opponent supplies features
or training targets.

Both candidates were then played against frozen hybrid74k at depth two,
4,096 updates, refresh four, 256 independent public trajectories per seat.
Private hands are integrated along each trajectory. The old round43 scores use
the same streams; confidence intervals on changes use paired observations and
the previously frozen control-variate coefficients.

| Model | P1 wins | P2 wins | Balanced wins [95% CI] | Paired change from original [95% CI], pp |
|---|---:|---:|---:|---:|
| Original round43, matched subset | 51.213% | 46.902% | 49.057% [48.167, 49.948] | Reference |
| Cold all-features + CALL residual | 47.221% | 45.567% | 46.394% [45.463, 47.325] | **−2.663 [−3.811, −1.516]** |
| Warm all-features | 50.879% | 46.983% | 48.931% [48.069, 49.793] | −0.126 [−1.194, +0.941] |

These are **head-to-head results, not exploitability**. The reference here is the
paired 256-trajectory subset, not the complete 1,024-trajectory final reference
quoted above. This explains the different reference point estimates.

Decision: do not promote the cold model merely because its saved-label error is
lowest. Retain the warm candidate for an on-policy learning pilot. A plausible
explanation for the cold regression is that fitting historical bootstrap labels
changes the visited PBS distribution and exposes different errors; this is an
interpretation, not a demonstrated cause.

### Label drift and search depth

A stratified set of 64 held-out PBSs covered nine latest-claim buckets. The same
frozen original network was used to label them with depth-two searches at
1,024/4,096 updates and refresh four/one. A smaller subset also received depth
three or four searches; the latest tail was solved through terminal states.
The complete probe took roughly one minute after setup.

Early old labels can differ from fresh labels by **0.1–0.2 utility units**.
In the late tail, old labels and fresh searches agree closely while network
predictions are substantially wrong. For example, at zero-based claim60:
old-label discrepancy **0.0024 / 0.0106**, network discrepancy **0.1585 / 0.4461**
for the two heads. At claim64, old-label discrepancy is approximately
**0.000013 / 0.00115**. A terminal depth-four teacher closely agrees there.

Deeper middle-game searches change targets by roughly 0.04–0.11 in the small
probe. These are approximate teachers, and the sample is stratified rather than
weighted like actual games. Nevertheless, this distinguishes two real problems:
stale early labels, and failure to approximate relatively stable late labels.
Increasing every search budget alone would not address both.

The new representations were also scored against those common *fresh* teachers.
Gains were smaller than on saved labels. The cold residual model's two-head
errors were 0.1283 / 0.2367, versus original 0.1596 / 0.2441. Its early first-head
error worsened, 0.1703 versus 0.1437. This reinforces the need for fresh-label and
whole-game checks rather than a single replay RMSE.

### Can we obtain many more labels almost for free?

We extracted values at internal reply nodes from the reach-aware averaged local
policy. Each player acts once inside a depth-two block, so linear per-iteration
policy averaging is reach-correct inside that block. Extraction costs about
**3 milliseconds per parent batch**, after the parent solve.

However, these are values of a particular one-action continuation under an
averaged-prefix belief. They are not automatically equilibrium labels for a
fresh two-action child solve. On high-reach early nodes, discrepancies from a
fresh child solve reached **0.2–0.4**. Rare branches could be much worse. Late
nodes often agreed substantially better.

**Decision: reject indiscriminate reuse of these values as training labels.**
The experiment is retained because it identifies exactly why the cheap shortcut
is not interchangeable with our current target generation. Extracting the PBSs
as candidates for fresh labelling remains valid.

### Current versus averaged leaf beliefs

A separate paired probe sampled the same public leaves under current-iterate
and linearly averaged prefix strategies, after 128, 512 and 1,024 updates. Both
PBS versions received fresh 2,048-update local labels with the same old network.

| Parent updates | Current-belief error, P1 / P2 | Average-belief error, P1 / P2 |
|---:|---:|---:|
| 128 | 0.211 / 0.341 | 0.216 / 0.310 |
| 512 | 0.219 / 0.258 | 0.202 / 0.273 |
| 1,024 | 0.208 / 0.253 | 0.203 / 0.268 |

There is no consistent large advantage here. This does **not** test an actual
CFR-AVG training run or disprove its potential. It does reject the easy claim
that merely querying our existing network on average beliefs solves its accuracy
problem. A proper CFR-AVG port still needs the value-difference and deployment
contracts described above.

## Runtime and correctness

The naive implementation added one CALL-feature matrix multiplication per public
claim. Replacing that loop with a padded batched matrix multiplication made the
added features practical. It never materializes one H-by-H matrix per leaf.
For 256-update searches, the all-feature overhead versus the original compact
network was about **12–21%**, depending on claim/batch. The original per-claim
version was markedly slower, especially at the opening.

Batch sweeps tested up to 256 / 512 / 1,024 PBSs in early/middle/late positions.
High early batches were slower per root, and the largest early/middle trials
reached the memory limit; the bounded sweep recovered normally. Selected
training batches: **8 / 16 / 128**. Selected evaluation batches:
**8 / 16 / 64**. Evaluation uses sorted private-iterate stop times; its optimal
batch sizes need not match target generation, which runs every requested update.

Checks cover actor swapping, CALL signs, blockers, boundedness, aggregate
zero-sum consistency, function-preserving warm transfer, grouped versus padded
features, generic versus specialized backups, and internal averaging. CUDA
query capture preserved policies, value targets and the play RNG bit-for-bit
for both seats. End-to-end collection, query labelling, fitting and checkpoint
round trips passed. The dashboard was checked in Chromium with no JavaScript
errors.

The earlier `fresh` metric fix changes reporting only. There was no evidence in
these checks of a sign/blocker bug invalidating the old game scores.

## Fresh-learning pilot and proposed continuation

Starting artifact: `model_warm_all.pt` from the frozen fit. Preserve the original
200k replay and validation assignments; shift its round ages consistently.

```mermaid
flowchart LR
  A[Warm feature network] --> B[Self-play local searches]
  B --> C[Fresh root targets]
  B --> D[Sample actual neural-query PBSs]
  D --> E[Independent local solves for labels]
  F[Old replay PBSs] --> G[Refresh selected labels]
  C --> H[Age-weighted replay]
  E --> H
  G --> H
  H --> I[Persistent Adam fitting and held-out selection]
  I --> A
  I --> J[Periodic fixed-hybrid evaluation only]
```

- Depth two, 1,024 updates; opening 2,048; refresh four. Full legal actions and
  the existing exploration and linear private-iterate deployment remain.
- 2,048 initially, up to 4,096 self-play trajectories per round.
- Increase the separate search-query labelling budget from 20% to **35%** of
  collection time. Increase old-label refreshing from 2.5% to **10%**, with a
  maximum of 1,024 refreshed rows instead of 256. Replace refreshed labels
  rather than retaining duplicate copies of them.
- Up to 16,000 fitting steps, LR1e-4, persistent Adam, original belief-weighted
  loss and counterfactual coverage floor. Select by held-out labels, not wins
  against the hybrid. Explicitly report the genuinely fresh subset.
- First run one complete round plus a 128-per-seat evaluation. Review before
  continuing for approximately six active hours. Longer-run checks: 128/seat
  after45 training minutes, 256/seat after each two training hours, and a final
  512/seat assessment on separate streams. These early checks are noisy alarms;
  they are not evidence of improvement by themselves.

Pilot output: `artifacts/pbs55_call_features_20261109`. Driver:
`scripts/run_pbs55_feature_learning.py`. All diagnostic results are under
`artifacts/pbs55_pipeline_20261109`; small JSON results have been downloaded to
the laptop. No checkpoints or original datasets were deleted.

## Final pre-launch review and launch

The first complete learning round took **767 seconds**: collection489s,
query labels172s, old-label refreshing50s, fitting52s, plus minor bookkeeping.
It generated 2,916 self-play and 3,533 query labels, and refreshed345 old rows.
The fit retained update6,700 of7,500 attempted: weighted validation0.17077 to
**0.16183**; genuinely fresh validation0.17981 to **0.15784**.

The 128-per-seat post-fit pilot against hybrid74k scored:

| P1 wins [95% CI] | P2 wins [95% CI] | Balanced [95% CI] | Evaluation time |
|---:|---:|---:|---:|
| 50.003% [48.095, 51.912] | 47.537% [45.896, 49.178] | 48.770% [47.511, 50.029] | 5.74min |

This is a noisy health check, not evidence that the feature model is stronger.
It supports a longer test because fresh-label fitting improves without the
large immediate regression seen in the cold model.

### Additional pipeline issue: which half-step produces our queries?

The previous query recorder observes the PBSs before the first alternating
update. P1 then changes its strategy, and P2's update queries different PBSs.
Those second-half queries were not explicitly represented in query collection.
This is a coverage limitation, not an invalidation of existing policy scores.

On eight held-out early parent PBSs, the first update changed the acting
player's leaf-factor distribution by mean total variation0.266,0.202,0.189 at
iterations129,513,1021 respectively. These means include all legal leaves,
including low-reach ones. On sampled queries, P2 RMSE before/after that update
was0.267/0.317,0.308/0.328,0.238/0.228. The small probe does not establish that
this is the dominant error source, but demonstrates a meaningful distribution
that the old recorder can miss.

**From learning round2, capture both half-steps.** At the two sampled refresh
iterations, compute a read-only prediction of the first regret update and
sample additional query PBSs from it. This duplicates only two half-step backups
per1,024-update solve. Both-seat CUDA tests verified unchanged policies,
targets and play RNG **bit-for-bit**; measured capture overhead was about2%.
The query-label time budget remains35%, so this broadens coverage rather than
silently doubling labelling cost. Logs count labelled queries by phase.

We also found that old-label refreshing previously excluded validation rows.
From round2, the same refresh sampling can select held-out PBSs; their validation
membership remains unchanged and they still receive no gradient updates. This
reduces stale-label bias in validation while preserving the group split.
The exact pilot config is retained in `config_pilot.json`; the explicit round2
change is recorded in `config_change_after_pilot.json`.

### Rejected runtime shortcut

Computing the first-action blocker contribution once for sibling leaves is
mathematically valid and passed double-precision tests. On this5v5 GPU kernel
layout it was **not faster**. Floating-point differences also propagated through
the iterative solves, so it is not advertised as bitwise equivalent. The
experimental `mass_layout='siblings'` path stays disabled; production retains
the measured dense path.

### Overnight configuration and stopping behavior

Launched approximately **02:34 UTC**, research58333403,
tmux`pbs55_call_learning`, dashboard18810. Resume the pilot checkpoint and its
Adam/replay, then continue to roughly **six active hours total**, including that
pilot. This should finish around08:15 UTC if uninterrupted, following about
90minutes of diagnostics before launch. The final512-per-seat streams are
separate from the pilot and periodic streams.

The wrapper allows three checkpoint-resume attempts after failures. A12GiB disk
guard and owner lock remain. Approximately88GB was free at launch; this run's
expected additional storage is only a few GiB. Save every completed learning
round, retain a rolling replay/optimizer checkpoint, evaluate the final model,
then stop the job and retain the VM. No old run is automatically resumed.

We did **not** switch to CFR-AVG, introduce action restriction, train against the
hybrid, or add unvalidated internal labels. Selective deeper search remains a
separate follow-up: the present evidence favors improving approximation and
fresh query coverage first. More rounds are now testing whether these concrete
changes compound into better play; that outcome remains open.

## First six-hour segment: results and continuation, 9 November 09:12 UTC

The run **did not stop after thirty minutes or crash**. It finished normally
at08:26:29 UTC after14 rounds: **5h08min training**, **1h02min evaluation**, and
about1min other work, totaling **6h11min active time**. The configured six-hour
budget was a round-boundary target with time reserved for final evaluation;
finishing a round and its final evaluation can overshoot it slightly. Round2's
cumulative training time was33.2min; the final evaluation itself took25.3min.
Neither is the whole-run duration. The dashboard API correctly returned all14
rounds when checked; we have not established which display led to the user's
thirty-minute impression. Total active hours and the evaluation-duration column
are now labelled explicitly.

![First six-hour learning results and runtime](../../figures/pbs55_feature_learning_6h_20261109.png)

### Whole-game matches against frozen hybrid74k

All searches use4,096 updates, neural refresh4 and the existing linear private
iterate sampling. Intervals are95% trajectory-sampling CIs, in percent. These
are **head-to-head results, not exploitability**. Periodic checks reuse the same
stream family; the final check uses a separate family. Do not pool observations
across different policies into a final-policy score.

| Policy / check | Training time in this run | Trajectories / seat | P1 wins [95% CI] | P2 wins [95% CI] | Balanced wins [95% CI] |
|---|---:|---:|---:|---:|---:|
| Previous fresh-data round43 | Prior run | 1,024 | 50.460 [49.787, 51.133] | 47.358 [46.861, 47.855] | 48.909 [48.491, 49.328] |
| Feature round1 / pilot | 12.8min | 128 | 50.003 [48.095, 51.912] | 47.537 [45.896, 49.178] | 48.770 [47.511, 50.029] |
| Feature round3 / early | 55.1min | 128 | 49.555 [48.092, 51.019] | 46.666 [45.162, 48.170] | 48.111 [47.062, 49.160] |
| Feature round6 / check1 | 123.3min | 256 | 49.947 [48.624, 51.269] | 46.215 [45.148, 47.282] | 48.081 [47.231, 48.930] |
| Feature round12 / check2 | 262.8min | 256 | 49.833 [48.695, 50.972] | 47.292 [46.267, 48.317] | 48.563 [47.797, 49.329] |
| **Feature round14 / final** | **308.0min** | **512** | **50.540 [49.601, 51.479]** | **47.572 [46.938, 48.206]** | **49.056 [48.490, 49.622]** |

The final balanced point estimate is only0.147pp above the previous run. This
does not establish an improvement. It remains below parity with the hybrid on
this final assessment. P1 is close to parity; P2 is still clearly weaker.
The early dip and later recovery are suggestive, but the changing sample sizes
and broad intervals do not establish a monotonic trend.

### What learned, and what remains unresolved

- Added **166,028 labels**:76,353 self-play root targets and89,675 query targets.
  Refreshed another9,452 old rows in place. Replay remains200,000 rows.
- All14 fits were accepted. Changing held-out-label RMSE went from0.17077
  before the first fit to0.14155 after round14; fresh-subset error at round14
  went0.14625 to0.13681 during that fit. Since labels and sampling weights
  change, the across-round decrease is not a fixed-ground-truth comparison.
- On the **same256 held-out round1 positions and unchanged labels**, error
  decreased0.17332 after round1 to0.15247 after round14. This supports actual
  fitting progress, but those are still approximate bootstrap labels.
- Round14 held-out error by seat was0.11515 /0.17365; unweighted error across
  hands was0.20019 /0.32070. P2 remains harder to approximate, consistent with
  the playing-strength imbalance without proving it causes that imbalance.
- Later fits often selected fewer steps: round14 selected1,300 of2,100 tried,
  compared with round2 selecting all16,000. Simply forcing more fitting steps
  is not supported by the current held-out selection. Changing targets,
  distribution shift and shallow search still limit what fitting can deliver.

This is evidence that better features and query coverage can improve
approximation **without yet improving the deployed policy**. More rounds may
help, but it is not established that they will. Continue the unchanged recipe
for a further comparable segment, rather than treating the prediction curve as
a playing-strength result.

### Runtime and resume details

| Component | Minutes, first14 rounds |
|---|---:|
| Self-play target collection | 204.3 |
| Additional search-query labels | 71.3 |
| Refresh old labels | 20.6 |
| Network fitting | 10.9 |
| Evaluation | 61.9 |

Collection and label solving dominate; fitting is only3.5% of training time.
The round2 sweep reconfirmed training batches8/16/128 for early/middle/late
claims; evaluation remains8/16/64. Larger candidates were tested, including
the memory limits. About87GB disk remained at continuation.

At approximately09:11 UTC, resumed the **round14 checkpoint**, including its
model, Adam state, replay, validation split, counters and tuned batches. Same
tmux`pbs55_call_learning` and dashboard18810. Command:

```text
/venv/main/bin/python scripts/resume_pbs55_feature_learning.py --hours 12
```

This means12 total active hours, not12 additional hours; roughly another six
hours, expected to finish around15:00 UTC with round-boundary variation.
Periodic256-per-seat checks continue every two cumulative training hours, then
a512-per-seat final check. No new training against the hybrid is introduced.

The first segment's summary is preserved as`summary_at_6h.json`; its final
evaluation remains in the results. The next final assessment gets its own
round-qualified label, avoiding accidental reuse or suppression of round14's
final result. Final assessments share the held-out stream family across
segments, separate from periodic checks. Budget extension is logged and is the
only recipe/configuration change. Three resume tests passed locally and on the
VM; actual round15 collection and100% GPU activity were verified. Code package
SHA-256:`62a135d9c843e01e4c4bd4206bc516b12495535038a55643a3a12c43623c385d`.
