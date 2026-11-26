# 5v5 PBS representation screen and continued learning

## One-hour continuation-baseline exploration (23:40-00:24 UTC, complete)

User authorized a bounded exploration before deciding on the overnight run.
GPU B is reserved for this screen; GPU A's learner is unchanged. B's original
round-30 checkpoint and replay remain read only, with its PAUSE marker intact.

### Hypothesis and construction

The previous compact baseline solved each latest-claim state with CALL at its
shallow frontier, then evaluated the resulting fixed policy to the end. The
new baseline constructs policies in descending claim order: its depth-two
local solves use the already constructed deeper suffix at their frontier.
Each local root uses uniform likelihood factors and the physical deal matrix.
Save the root policy for every own hand, and exactly back up the resulting
fixed continuation pair.

This remains a simplified last-claim policy, not a full-game equilibrium.
In particular, a local solve's second-action policy is not stored: play at
that later state uses its separately saved root policy. There is no claimed
monotonic improvement guarantee from the backward construction.

The exact P1 payoff tables, including chance/blocker weights, occupy
33,888,960 bytes (32.32 MiB): actor x 70 states x 246 x 246 hands. Their
contraction with fresh likelihood factors supplies both players' conditional
values at a PBS. No rollout or local solve is required to query this frozen
baseline. Both hands are used to score fixed policies; neither policy observes
the opponent's private hand.

### Prespecified fitting comparison

- Reuse the exact B30 split from the small model-family screen: 16,384 train,
  1,024 validation, 2,048 test PBS. No new labels or opponent matches.
- Two seeds, matched minibatch streams, batch 1,024, Adam 1e-4, weighted MSE.
  Cold fits: up to 24,000 updates or 240 seconds, validation selection every
  500 updates. Warm fits: up to 8,000 updates. Save curves and selected steps.
- Cold candidates: CALL reference; old-policy residual; backward-policy
  residual; CALL residual with backward-policy values as additional inputs.
  Both policy-input variants retain exact CALL inputs. Existing-input weights
  are matched at initialization; the new input columns start at zero.
- Warm comparison: B30 with extra fitting versus B30 with zero-initialized
  continuation inputs and the same extra fitting. Retain the trained function
  at initialization; do not mistake a cold-versus-warm difference for a
  baseline benefit. Warm comparisons retain B30's historical selection caveat.
- Report full-vector held-out error, both seats, ordinary/query positions,
  claim blocks and concentrated ranges. These are bootstrap-target errors,
  not exact game values or exploitability measurements.
- Measure complete 256-update local solves at latest claims -1, 24 and 50,
  batches 8, 16 and 128 respectively, refresh-4. Measure baseline contractions
  inside search with changing beliefs; do not time cached PBS lookups alone.

### Correctness and isolation

`tests/test_pbs_continuation_baseline.py` compares the fixed-policy backup to
an independently expanded small game tree, checks conditional values and
blocker handling, and verifies unchanged warm predictions after adding inputs.
The GPU driver compares grouped contractions to direct PBS evaluation, checks
both actors and sparse ranges, and compares eager and captured search. Full
float32 establishes numerical parity; production timing uses the existing
matmul precision. A tiny smoke exercises all fit and serialization paths.

Code: `scripts/pbs_continuation_baseline.py` and
`scripts/probe_pbs_continuation_baselines.py`. Output:
`artifacts/pbs55_baselines_20261110`. No production learner source is changed,
and no overnight learner is automatically launched by this finite screen.

### Completed 16k-position comparison and runtime checks

The initial screen completed at 00:11:27 UTC after 20.4 minutes. Values below
are means across two fitting seeds; every model uses the same 2,048 test PBS.

| Cold model | Test RMSE | Relative to CALL |
|---|---:|---:|
| CALL residual | **0.12801** | reference |
| Old fixed-policy residual, with CALL inputs retained | 0.13368 | 4.43% higher error |
| Backward fixed-policy residual, with CALL inputs retained | 0.13366 | 4.41% higher error |
| CALL residual + backward-policy inputs | 0.13019 | 1.70% higher error |

Both warm alternatives, in both seeds, selected update zero: the unchanged
B30 network, test RMSE 0.09501. Additional fitting on the small subset did not
improve validation error. This does not establish that either architecture is
at its eventual ceiling. In particular, cold training uses only a subset of
the available replay, and warm validation was initially checked every 500
updates. The full-data checks below address these specific limitations.

![Baseline fitting and timing comparison](../../figures/pbs55_continuation_baselines_20261110.png)

![Baseline fitting curves](../../figures/pbs55_continuation_baseline_curves_20261110.png)

The code optimization reduced additional-input overhead from 16-18% to
7-8%. Timings are **per batch of complete 256-update local solves**, excluding
one-time graph capture, not per decision/game:

| Root (last-claim index) | Batch | CALL | CALL + policy inputs | Replace baseline |
|---|---:|---:|---:|---:|
| Opening (-1) | 8 | 0.952 s | 1.023 s (+7.4%) | 1.116 s (+17.2%) |
| 24 | 16 | 0.736 s | 0.792 s (+7.6%) | 0.863 s (+17.3%) |
| 50 | 128 | 0.959 s | 1.027 s (+7.1%) | 1.115 s (+16.3%) |

All use refresh-4 and production matmul precision. Both actors' full-float
grouped-versus-direct counterfactual discrepancies were below 6e-9. Eager
versus captured values matched exactly in the checked solves. Skipping unused
auxiliary-input contractions also produced exactly identical checked values.
Baseline replacement always continues to recompute its offset using current
beliefs; only the auxiliary input calculations are skipped between refreshes.

### Follow-up decisions during the bounded exploration

The initial real baseline errors were CALL 0.38119, old policy 0.32207,
backward policy 0.32192. Backward construction alone barely changed this
metric. The first completed CALL fit had training-subset RMSE 0.06121 versus
held-out 0.12846, indicating a substantial generalization gap on the selected
16k training positions. This is not evidence of a fundamental network ceiling.

To address that limitation, queue a second matched comparison using **all
89,159 eligible training groups**, with the original 1,024 validation and
2,048 test positions unchanged. Test CALL versus CALL+backward-policy inputs,
two seeds, the same 24k-update/240-second cap. No new targets are generated.
This follow-up is in `artifacts/pbs55_baselines_20261110/full_data`.

A short full-data warm comparison is also queued in `full_warm`: two seeds,
2,000 updates, checking 50/100/200/300 updates before the ordinary 500-update
cadence. It uses the same MSE loss and LR as the initial screen. This checks
whether the first warm test missed a short improvement or lost one through
restricting the training data. All models still select using validation only.

The first full search timings showed 16-18% overhead. For the additional-input
version, the policy value is needed only on neural refresh updates: skipping
the unused intervening contractions preserves the deployed function exactly.
The replacement-offset version still requires fresh policy values every
update. A separate finite timing job checks that optimization against the
always-fresh implementation for both actors before measuring its throughput;
it also precomputes the constant signed CALL matrices. Its output is
`artifacts/pbs55_baselines_20261110/optimized_timing`. The original benchmark
and its source files remain preserved. All jobs share the same GPU lock.

### Full-data results and longer fitting

The all-training-group comparison completed in 6.9 minutes; the finer warm
comparison took 82.7 seconds. Both use the same held-out positions as before.
The following are means over two seeds:

| Initialization / training pool | CALL test RMSE | CALL + continuation inputs | Interpretation |
|---|---:|---:|---|
| Cold / 16,384 PBS | 0.12801 | 0.13019 | Additional inputs worse |
| Cold / 89,159 PBS | 0.10882 | 0.10719 | Additional inputs 1.50% lower test error |
| Warm B30 / 89,159 PBS | **0.09211** | 0.09309 | CALL-only extra fitting better |

The cold full-data validation means were effectively tied: CALL 0.10898,
additional inputs 0.10900. The warm models selected update 1,500 for both CALL
seeds, and 1,500/500 for the two additional-input seeds. Frozen B30 before
extra fitting was approximately 0.09501 on the same test set. These warm
results still have the source model's historical validation-selection caveat.

![Effect of training-data coverage](../../figures/pbs55_baseline_data_volume_20261110.png)

Using all available training groups reduced cold CALL test error by about
15% at the same 24k-update cap. **This demonstrates a limitation of our small
saved-data screen, not that the production learner only used 16k positions.**
The production run already uses a larger replay and carries learned weights
across rounds. It does not establish that collecting 5x more new positions
would give a comparable production-strength gain.

Since the full-data cold fits were still improving at the cap, give the first
prespecified seed's two selected models an additional bounded fitting phase:
fresh Adam at 3e-5, at most 60k additional updates or 180 seconds per model,
the same validation selection and 6k-update patience. This was a matched
refitting phase from saved weights, **not an optimizer-state resume**.

| Additional fit from selected full-data model | Validation RMSE | Test RMSE | Selected / attempted additional updates |
|---|---:|---:|---:|
| CALL | **0.10479** | **0.10520** | 31,000 / 31,500 |
| CALL + continuation inputs | 0.10778 | 0.10566 | 2,500 / 8,500 |

CALL reached its time cap; the additional-input model stopped for validation
patience. Thus the small early test advantage of extra inputs did not persist
in this longer paired fit. This is one seed and a finite budget, not an
asymptotic convergence claim. The phase finished at 00:24:11 UTC in 236 seconds.

### Decision after the exploration

Retain the exact CALL baseline for the next production run. We have not found
a consistent fitted-error gain from these fixed-policy baselines, and they
add 7-8% runtime as inputs or 16-18% as a replacement offset. No playing
strength or exploitability gain was measured: this exploration generated no
new matches or search labels.

The compact construction and runtime are usable for future baselines. A
plausible limitation of this particular baseline is that its actions were
constructed under full-support reference beliefs: its values respond exactly
to new PBS weights, but the underlying fixed policy does not adapt to those
weights. This is an interpretation, not something the fitting screen proves.

All finite jobs exited. B's original training PAUSE remains and the GPU is
idle; A's learner was not changed. No overnight learner was launched. Small
metrics, logs, manifests and the full-data split were downloaded in a verified
343,589-byte archive at
`artifacts/pbs55_baselines_20261110/final_results.tar.gz`, SHA256
`f83b555330357a024ea2cab52dc35c2ce5d453537c7c4aa303ff40281ef709e8`.
Fitted models and baseline tables remain on B. Plots are reproducible with
`scripts/plot_pbs_continuation_baselines.py`.

## Follow-up: saved-data model families and input removal (23:00 UTC, complete)

User authorized a small comparison of regression, trees and neural residuals,
and an explanation of the full joint belief. The interactive local visual is
[PBS joint beliefs](../../explainers/pbs_joint_beliefs.html). It shows both a
physical-card toy example and the actual 246 x 246 joint matrix, its marginals,
conditional beliefs, and the incorrect independent-marginal product.

The finite screen completed on GPU B in **216 seconds**, leaving GPU A learning.
Source is B's paused round-30 resumable checkpoint. Output:
`artifacts/pbs55_saved_models_20261110`; driver:
`scripts/screen_pbs_saved_models.py`. The checkpoint is read only; no new
search targets, matches or continuation-policy tables are generated.

### Prespecified comparison

- 16,384 training, 1,024 validation and 2,048 test PBS groups, sampled from saved
  B-generated/refreshed rows. Group identical and seat-symmetric positions;
  retain the newest label and keep any original validation group out of train.
  Partition those original held-out groups into validation and reserved test.
- Every selected PBS gets equal metric weight; both players get equal weight.
  Hand weights are 90% blocker-corrected posterior plus 10% counterfactual
  coverage. All reported final metrics integrate all 246 hands per player.
- References: exact CALL and frozen B30. B30 has extensive prior training and
  used the original validation set for selection; it is a context reference,
  not a fresh-model comparison with equal training history.
- Cold vector MLPs: all 1,602 B inputs; remove 492 full marginal inputs; remove 492
  likelihood inputs. Retain CALL inputs, rank summaries, exact blocker
  arithmetic, both output heads, and bounded zero-sum projection in each.
- Ridge regression; ridge plus a vector MLP residual; shared scalar MLP;
  CUDA boosted trees with maximum depths 4 and 6. These search model classes,
  not additional depth in the game tree.
- Scalar models receive the full 1,602 PBS inputs plus 65 explicit seat/hand/
  claim-relative features. They share 262,144 sampled hand rows (8 hands per
  seat per training PBS), sampled with the same hand weighting. The shared
  scalar MLP controls for the sampled-row representation used by the trees.
  Vector MLPs integrate every hand during fitting; this training-data
  difference must not be attributed entirely to model class.
- Neural fits: one seed, Adam 1e-4, MSE, at most 8,000 updates or 120 seconds
  (checked every 250 updates), validation checkpoint selection. This differs
  from the production Huber objective. Ridge tunes five regularizers on
  validation. Trees use at most 400 rounds or 120 seconds and validation early
  stopping. Fit curves and attempted/selected steps are retained.
- All families use exact CALL plus a learned correction. The ridge+MLP model
  adds the fitted linear correction before learning a further residual.
  New fixed continuation policies are deliberately deferred.
- Measure all-hand held-out RMSE, both seats, internal-query/ordinary roots,
  early/middle/late and narrow ranges, output consistency, and inference at
  8/32/128 PBS. Candidate inference timings start from cached common PBS features;
  they include scalar-hand expansion and output projection, but exclude
  common feature construction. They are not end-to-end search timings.
  Two exceptions must not be used as speed comparisons: frozen B30 also
  reconstructs features; ridge+MLP reads a cached ridge offset, omitting the
  cost of generating that offset at a new PBS.

This is a bounded fitting screen, not a conclusion about eventual convergence
or playing strength. A candidate still improving at its cap should not be
declared inferior at convergence. Validation selects fits; test metrics are
reported after selection. Warm B30 comparisons have the historical selection
caveat above. No new policy is deployed by this job.

### Checks and launch

Two unit checks passed locally and on the VM: exact input-column removal,
and symmetry-aware split grouping. A tiny GPU smoke exercised all 10 reference/
model paths, serialization, finite bounded zero-sum outputs, and CUDA XGBoost
with zero-copy CuPy/PyTorch handoff. It caught and fixed a reference-model
device-placement issue before production. The real finite job started 22:57 UTC
under tmux `pbs_saved_models`, using the existing GPU lock and leaving B's
training PAUSE intact. Libraries added on the VM: XGBoost 3.4.1,
scikit-learn 1.9.1 and CuPy 14.2.0 (CUDA 13).

The visual's actual JavaScript mathematics passed normalization, physical-deal
symmetry, 246-hand enumeration, 14,940 impossible-pair checks, toy posterior and
factor-versus-full-matrix contraction checks. Chrome checks passed desktop and
mobile overflow, presets, impossible evidence, sliders, cell inspection, and
absence of JavaScript errors.

### Results

![Saved-PBS input and model comparison](../../figures/pbs55_saved_models_20261110.png)

RMSE is in the [-1, 1] utility scale. Lower means closer to saved bootstrapped
labels, not necessarily closer to the true game value.

| Model | Test RMSE | P1 | P2 | Fitting seconds |
|---|---:|---:|---:|---:|
| Exact CALL reference | 0.38119 | 0.29747 | 0.44958 | — |
| Frozen B30, long-trained reference | 0.09501 | 0.06629 | 0.11687 | — |
| Cold MLP: factors + marginals | 0.13035 | 0.10198 | 0.15357 | 46.6 |
| Cold MLP: remove full marginals | 0.13033 | 0.10291 | 0.15291 | 45.8 |
| Cold MLP: remove likelihood factors | 0.12950 | 0.10174 | 0.15228 | 44.5 |
| Linear regression | 0.26416 | 0.23274 | 0.29223 | 0.4 |
| Linear + MLP residual | 0.13460 | 0.10775 | 0.15692 | 46.1 |
| Shared scalar MLP | 0.14650 | 0.11615 | 0.17156 | 23.0 |
| Boosted trees, depth 4 | 0.15069 | 0.12299 | 0.17403 | 1.8 |
| Boosted trees, depth 6 | 0.13606 | 0.10931 | 0.15835 | 2.6 |

Times exclude shared data preparation; tree times exclude shared quantile
construction. All vector fits reached the 8,000-update cap. The three input
variants selected update 7,750; linear+MLP selected 7,000; scalar MLP selected
4,000. Both tree fits selected all 400 trees. These are short-budget results,
not demonstrated asymptotic plateaus, and there is only one training seed.

**Interpretation:**

- Supplying both full vector pairs did not materially improve this short fit.
  Removing the factors was 0.65% lower in RMSE; removing marginals was almost
  identical. That is enough to justify a simpler input candidate, not to
  declare a robust representation winner. CALL features and rank summaries
  still carry blocker-derived information in all three variants.
- Linear regression explains some structure but is far less accurate. Its
  neural residual improved early-claim RMSE (0.0652 versus 0.0701) while losing
  overall and on narrow ranges (0.1945 versus 0.1846). Thus a single aggregate
  metric also hides meaningful differences between kinds of PBS.
- Trees are a credible comparison model: depth 6 beats the scalar MLP on the
  same sampled-hand training rows. It does not beat the vector MLP here. At
  128 PBS, all-hand prediction takes 6.90 ms for depth-6 trees versus 0.62 ms
  for the vector MLP (and 3.17 ms for the scalar MLP), excluding common feature
  construction. Scalar hand expansion contributes to this cost. More trees
  could improve the fit, but their current all-hand inference is already
  about 11 times slower than the vector model.
- Frozen B30's 0.0950 is useful context, but its training history and original
  validation selection differ. It cannot establish that the alternative
  representations would remain worse after comparable continued learning.
- All scored outputs were finite, bounded, and passed the zero-sum check
  (maximum discrepancy below 1e-4). No new model was deployed. B remains
  paused; A's learning run was untouched.

The small result files are saved locally in
`artifacts/pbs55_saved_models_20261110/`: `results.json`, `manifest.json`,
`status.json`, `events.jsonl`, and `report.md`. The VM also retains split IDs,
fitted weights and test predictions. The plot is reproducible with
`scripts/plot_pbs_saved_models.py`. Fixed-policy continuation baselines remain
for a separate discussion; this screen used exact CALL throughout.

## Question

Can a different representation fit the modified CFR-AVG targets from GPU B
more accurately without making search prohibitively expensive? GPU A is
reserved for this screen; B continues its existing learning run unchanged.

This is a supervised screen followed by continued self-play learning. Lower
held-out error on frozen, bootstrapped targets is not evidence of lower
exploitability. The historical hybrid is used only for evaluation.

## Frozen source

- GPU B `58333403`, `artifacts/pbs55_seat_B_20261110/checkpoint.pt`, round18.
- Immutable hard link made while the live writer uses atomic replacement;
  transferred with Vast remote-to-remote copy to GPU A `55757575`.
- Export: `artifacts/pbs55_representation_source_20261110/checkpoint.pt`.
- Size848,303,733 bytes; SHA256
  `56287a634bfc93a554ea1dd4273d35cdb8c7a8cf2cfaf41ce3c49350a6313fd1`.
- Replay contains both inherited cold labels and B-generated/refreshed labels.
  The screen uses B labels (`birth > 0`); birth denotes last label refresh,
  not necessarily the PBS's original collection round.
- Split identical PBS groups together, retain the existing validation groups,
  and partition those groups into validation and reserved test. Fresh screen
  models are selected on validation only. The source B model historically used
  the combined validation set for early stopping, so the reserved half is not
  a pristine external test for warm-start models. Report both seats and strata.
- Actual split:81,435 B-labelled rows (81,099 unique groups),71,194 training,
  5,090 validation and5,151 reserved test.118,565 inherited rows excluded.
- Additional transfer set:11,749 rows labelled/refreshed by B in round19;
  exclude any PBS group present in the full200k frozen source, including
  inherited rows that the warm model previously trained on. This leaves10,960.

## Candidates

1. Matched fresh fit of the current fixed-seat representation as a reference.
2. Explicit claim requirements, hand-supply/deficit summaries and rank-pair
   moments, retaining full likelihood factors and blocker-corrected marginals.
3. Shared hand decoder: encode the PBS once, decode all hands using explicit
   rank counts and claim-relative hand features; retain fixed P1/P2 identities.
4. A public-value scalar and posterior-centred hand deviations, with the same
   bounded zero-sum output contract.
5. A fixed last-claim-only continuation baseline plus a learned signed residual.
   Construct its policy from shallow solves with exact CALL leaves, independently
   of replay targets and the hybrid opponent. Backward evaluation is exact for
   that fixed policy, not an equilibrium claim for an imperfect-recall game.

Follow-ups motivated by the first screen: scale probability inputs by246 or
use `log1p(246*p)`; retain CALL features alongside the policy baseline; test a
larger shared decoder; test a rational bounded-residual output. These do not
change actual beliefs or legal actions. The rational head does not remove all
saturation: outward residuals at a baseline of exactly+/-1 remain saturated.

**Warm transfer matters:** the existing B18 model scores validation0.0990 and
reserved-test0.1013, substantially better than the fresh fits. Therefore also
test warm base, explicit features, scaled inputs and additional log-density
features. Copy B's original layers, insert zero-weight new features, or rescale
the corresponding first-layer weights to preserve predictions initially.
Verify this numerically. Warm fits share fresh Adam and matched minibatch seeds;
the selected fit's Adam is retained for continued learning.

Compare equal fitting budgets, fitting curves, complete inference cost and
actual local search time. A shared decoder is not assumed faster. Only the
learned residual can be cached: baseline values, posterior weights and
counterfactual masses must use the current beliefs on every alternating step.

## Validation and launch gates

- Verify the copied checkpoint hash, label finiteness, bounds, zero-sum
  consistency, inherited-label counts and group separation.
- Check dense and grouped baseline contractions agree, terminal CALLs retain
  exact payoffs, and CPU/eager/CUDA graph paths agree within floating precision.
- Check complete output vectors, serialization/resume and continued fitting.
- Run cheap matched whole-game checks for the finalist(s); report their broad
  intervals and avoid selecting on sampling noise alone.
- Launch the strongest practical candidate on A with modified CFR-AVG,
  refresh4, persistent Adam, ongoing self-play/query labels and periodic matches
  against hybrid74k. Leave B unchanged. Run until paused, with disk guards,
  rolling resumable checkpoint and dashboard on18805.

## Results

### Initial frozen-data screen: 36 fits, 18 alternatives

Two fitting seeds per alternative; up to16,000 Adam updates, batch1024,
learning rate1e-4, belief-weighted Huber loss. Early stopping retains the best
validation checkpoint. Cold models commonly stopped after8k–14k updates;
warm models generally needed only200–1,000 accepted updates. Thus the budget
cap is matched, not the number of accepted updates. Warm candidates use the
same minibatch streams; cold architectures consume different initialization
RNG draws, so their minibatch streams are not exactly paired.

The table shows **means over two seeds**, in signed-utility units. The final
column uses10,960 later B19 positions after removing789 overlapping rows.
The initial check excluded only B-labelled groups; the final audit also
removed576 positions overlapping inherited source data. All numbers and
figures below use the corrected exclusion.
Its row weighting differs from the frozen replay weighting; compare models
within each column, not the absolute errors across columns.

| Representation | Validation RMSE | Reserved-test RMSE | Later B19 RMSE |
|---|---:|---:|---:|
| Original trained B18, no extra fit |0.09900|0.10131|0.09431|
| Cold: current inputs |0.11773|0.11909|0.11191|
| Cold: claim/hand summaries |0.11690|0.11821|0.11094|
| Cold: summaries + log-density inputs |**0.11477**|**0.11775**|0.11160|
| Cold: scaled probability inputs |0.11659|0.12280|0.11674|
| Cold: summaries + scaled probabilities |0.11602|0.12189|0.11498|
| Cold: log-density inputs alone |0.11711|0.12006|0.11380|
| Cold: public scalar + hand deviations |0.11741|0.12048|0.11151|
| Cold: shared hand decoder |0.12487|0.12802|0.11900|
| Cold: larger shared decoder |0.12577|0.13017|0.12036|
| Cold: shared decoder + public scalar |0.12344|0.12751|0.11769|
| Cold: rational residual output |0.11944|0.12230|0.11443|
| Cold: fixed-policy baseline |0.12328|0.12443|0.11800|
| Cold: policy baseline + summaries |0.11863|0.12044|0.11296|
| Cold: policy baseline + CALL features |0.11943|0.12078|0.11359|
| Warm: current inputs, extra fitting |0.09881|0.10145|0.09419|
| Warm: add claim/hand summaries |0.09882|0.10142|0.09417|
| Warm: rescale probability inputs |0.09900|0.10131|0.09431|
| Warm: add summaries + log-density |**0.09876**|0.10141|**0.09417**|

![Representation screen](../../figures/pbs55_representation_screen_20261110.png)

**Interpretation:** explicit summaries plus log-density were the strongest
cold-fit family on validation, with approximately1.1% lower reserved-test
RMSE than the cold reference. The warm improvement is tiny: about0.14% on
later B positions relative to original B18, and no reserved-test improvement
over original B18. The screen does **not** establish stronger play. Retaining
B's accumulated learning is much more valuable than switching to a freshly
fitted architecture in this budget. The source model has much more prior
training, so its advantage is not an equal-compute architecture comparison.
Against warm extra-fitting of the existing representation, the added
features improve mean later-set error by only about0.03%: effectively a tie
at this scale. The existing model already has full ranges, hand summaries
and exact CALL values, so these tests add to a fairly rich representation.

### What the useful features actually are

The selected family keeps every original input and adds:

- The current claim's six rank requirements and six category indicators.
- For each player's blocker-corrected range: a histogram of missing cards,
  expected missing counts by rank, and pairwise rank-count moments. These
  provide explicit cross-rank information rather than only marginal counts.
- `log1p(246*p)` for both likelihood vectors and both posterior marginals.
  The raw vectors are retained too. This changes network inputs only; search
  continues to use the exact full ranges and blocker matrix.

This is2,664 inputs and2.142M parameters, versus1,602 and1.598M for B.
Outputs remain fixed P1/P2 hand vectors, exact CALL plus signed residual,
with bounded zero-sum projection. No square roots or actor-dependent swap.
The existing inputs already include the pair/trips summary probabilities;
those are retained, not counted as a new discovery here.

Warm transfer inserts zero-weight columns. With full float32, predictions
match the source within3.1e-6. CUDA's production matrix precision changes
rounding when the first layer's width changes: maximum observed initial
difference0.000669. The transfer check originally caught this; testing full
float32 distinguished rounding from an incorrectly mapped feature vector.
The scaled warm model uses256 rather than246 so its inverse weight scaling
is exactly representable; neither seed accepted an update at the tested LR.
This rejects that optimizer/scale combination, not every possible rescaled
training recipe.

### Baseline result

The last-claim-only baseline was cheap to construct: approximately20seconds
for shallow policy construction plus exact backward evaluation. Before any
fitting it reduced held-out error from about0.362 with immediate CALL to0.311.
However, its **fitted residual model was worse** than the fitted CALL-residual
reference. Retaining CALL features alongside it did not rescue it. A closer
initial baseline is therefore insufficient evidence of an easier learning
problem. We retain CALL for the longer run.

### Where the remaining prediction error sits

![Prediction error by seat and position](../../figures/pbs55_representation_strata_20261110.png)

On the later B19 set, original B18's belief-weighted error is0.0613 for P1
and0.1185 for P2. Its counterfactual-weighted P2 error is0.1758. Internal
queries and concentrated beliefs are harder than ordinary self-play roots.
The added features do not remove this pattern. These targets themselves are
bootstrapped local-solve estimates; this is not error against exact game values.

### Numerical checks

CPU and GPU gates cover sparse ranges, exact CALL reproduction at zero
residual, bounded outputs, zero-sum consistency, finite gradients, grouped
versus direct baseline contractions, eager versus CUDA-graph search, both
seat identities, and complete/compact checkpoint reloads. The fixed-policy
backward evaluator also agrees with an independent recursive calculation on
the final three claims.

Saved target zero-sum residuals: mean2.12e-5,99th percentile1.38e-4,
maximum7.14e-4. Maximum saved target magnitude1.000833. These are small
numerical inconsistencies in the source labels; labels were not silently
clipped or altered for the screen.

### Continued-learning decision

Finalist: `warm_augmented_density_s101`, chosen by validation error before
whole-game results. Its validation0.098607 is the best warm-screen result;
reserved test0.101574 and later-set0.094441 show why we must not overinterpret
that selection. The other seed transfers slightly better on the later set.

Actual-search tuning, fresh collection/fitting/resume checks and an initial
matched deployment check passed. The longer run tests the idea that
these features become useful as the policy and its query distribution change;
it is not presented as an already proven improvement.

Small screen evidence is stored locally in
`artifacts/pbs_representation_results_20261110/`; plotting script
`scripts/plot_pbs_representation_screen.py`. Full candidate checkpoints and
logs remain on GPU A under `artifacts/pbs55_representation_screen_20261110`.

### Whole-game deployment check

Both policies use4,096 search updates, refresh4, the same128 trajectories per
seat and matched random streams. Private hands are integrated; fixed control
variate coefficients come from an independent historical pilot. These are
**win rates against hybrid74k, not exploitability**.

| Policy | P1 wins [95% CI] | P2 wins [95% CI] | Balanced wins [95% CI] | Minutes |
|---|---:|---:|---:|---:|
| Original B18 |51.589% [49.825,53.352]|49.835% [47.887,51.783]|50.712% [49.398,52.025]|10.36|
| Selected warm feature model |52.934% [51.649,54.218]|49.588% [47.790,51.385]|51.261% [50.156,52.365]|11.69|

Paired balanced difference **+0.549pp [−0.543,+1.641]**. This passes the
practical regression check but does not establish an improvement. The
representation was selected before these match results, using validation.

### Search cost and batching

Measured256-update local solves, same roots and batch sizes:

| Latest claim index | Batch | Original B18 seconds | Feature model seconds | Extra cost |
|---|---:|---:|---:|---:|
|8|8|0.709|0.814|14.9%|
|30|16|0.550|0.620|12.7%|
|52|128|0.728|0.828|13.7%|

The sweep reached128 early (memory failure),256 middle and1,024 late. The
fastest measured batches are **8/16/128**. Larger batches usually increased
per-root time. Production adapts downward when a cohort has fewer roots.
The initial candidate match used4/16/64, the first within10%-of-best choice;
the long run uses the actual measured minima. Shared engine/source checks
matched both seats' policies bitwise at the same source weights.

The small learning smoke produced44 self-play labels plus query labels,
checked finite values and optimizer execution, and reloaded predictions
bitwise. Its tiny held-out sample rejected the fit and correctly restored the
starting model; the production result below establishes fresh learning separately.

## Long run launched on GPU A

- VM55757575, tmux `pbs_representation_learning`.
- Driver `scripts/run_pbs_representation_learning.py`; durable retry wrapper
  `scripts/launch_pbs_representation_learning.py`.
- Output `artifacts/pbs55_representation_learning_20261110`.
- [Dashboard A](http://localhost:18805); [unchanged B](http://localhost:18810).
- Warm B18 weights plus the selected screen fit and its Adam state.81,435
  B-labelled replay rows; inherited cold labels removed. This replay cleanup,
  extra fitting and batch tuning mean this is **not an isolated representation
  ablation** against the ongoing B run.
- Modified linear CFR-AVG, depth2,1,024 training updates,2,048 at the opening,
  refresh4 for the neural residual only. Fresh CALL, posterior projection and
  counterfactual masses on every alternating step. Private linearly sampled
  iterate play and corresponding average-belief handoff retained.
- Start2,048 trajectories per round, adapt toward20minutes of collection,
  capped4,096. Query labelling35% of collection time; older-label refresh10%.
- Persistent Adam, LR1e-4, batch1024, maximum16k fitting steps, validation
  early stopping;90% posterior +10% counterfactual-coverage hand weighting;
  replay capped200k. No hybrid opponent in training.
- Initial match reused;128/seat after45 training minutes,256/seat each2
  training hours,4,096 search updates. No duration deadline.
- Atomic rolling resumable checkpoint and approximately8.2MiB compact policy
  snapshot per round. Static game tensors are rebuilt and reload-checked.
  8GiB disk guard; roughly9.9GiB free immediately after launch. Replay growth
  will use about another0.5GiB. No old files were deleted.

Verified actual collection advancing with97% GPU utilization, not merely a
launcher process. B was also advancing at100% GPU utilization, completed21
rounds at the check. Old A's deeper-search experiment remains paused.

### First production learning round

Round1 completed in21.97minutes:15.02minutes self-play,5.26minutes query
labelling,1.50minutes older-label refresh and10.6seconds fitting. It added
3,107 self-play +3,164 query labels and refreshed441 old labels. Replay is
87,706 rows. No impossible joint deals occurred;166 exploratory unsupported
action fallbacks used the existing collector's fallback convention.

The fit was **accepted** at600 updates: held-out weighted RMSE
**0.099432→0.097327**, fresh-row RMSE **0.100131→0.095847**. The saved
policy and rolling resumable checkpoint confirm that the new branch is
collecting data and learning. These are fitting results, not a new playing
strength measurement. Next collection budget is2,560 trajectories.

## Targeted follow-up: hand-conditional opponent features

After the first round, a short boundary screen tests a more structural idea.
The previous features summarize each player's public marginal range. A
particular possible own hand changes the opponent's distribution through
blockers. Supply that conditional information explicitly:

\[
 E[F(H_2)\mid H_1=h,\beta]
 = \frac{\sum_g D(h,g)y_gF(g)}{\sum_g D(h,g)y_g}.
\]

Here `D` is the exact chance/blocker matrix and `y` is P2's public likelihood
factor. There is a corresponding expression for P2's possible hands. `F`
contains six normalized rank counts and three pair/trips summary indicators.
This uses the public belief and enumerates **every possible own hand**; it
does not inspect an actual hidden opponent hand.

Two tests, each with two fitting seeds:

1. Add these nine conditional features directly to each hand's shared decoder,
   keeping the global context small. Parameter count is essentially unchanged
   from the earlier shared decoder, making the comparison informative.
2. Add the complete conditional feature vectors to a warm dense B18 model,
   with zero-weight new columns to preserve the initial predictions.

CPU correctness checks compare the matrix contractions with explicit weighted
sums, alongside the existing value/search checks. The boundary helper
`queue_pbs_conditional_followup.py` owns a temporary PAUSE marker and resumes
the already-running A learner after the screen, including if the test fails.
B remained untouched. The results below informed the decision to retain the
existing long run; a more elaborate feature computation was not assumed better.

### Follow-up result: keep the existing long run

Four additional fits completed, bringing the total to **40 fits across20
alternatives**. Both new forms passed CPU/GPU contraction and search tests.

| Form | Mean validation RMSE | Mean reserved-test RMSE | Mean later-B RMSE |
|---|---:|---:|---:|
| Shared decoder, original |0.124875|0.128021|0.119002|
| Shared decoder + conditional opponent features |0.123941|0.128612|0.118306|
| Warm dense + conditional opponent features |0.098967|0.101232|0.094049|
| Selected warm summaries + log-density |0.098764|0.101410|0.094170|

The shared decoder still trails the ordinary dense model. The conditional
warm model is effectively tied on the prediction checks, with weaker
validation and a much larger dense input:6,108 features versus2,664. One seed
rejected all updates; the other selected1,000. This does not rule out a better
learning rate or decoder design, but there is no clear gain here to justify
switching the running policy.

A proposed lower-learning-rate check was **not run**: the learner had already
resumed, and its waiting helper was cancelled rather than interrupt another
round. There are no pending fitting screens. The learner resumed from its
round1 checkpoint with model, Adam and replay intact; round2 collection was
verified. B continued throughout.

## Recommendation after this screen

Keep the ongoing modified CFR-AVG run with warm learned weights, exact CALL
baseline and the additive claim/hand/log-density features. The latter are a
small, plausible improvement to test through repeated learning, not a solved
representation breakthrough. Avoid restarting from the cold shared decoder
or replacing CALL with the tested fixed-policy baseline on current evidence.

If continued learning plateaus, the next useful comparison should examine
fresher/stronger targets and error on the search queries that drive decisions.
These experiments do not show that adding more redundant summaries alone is
likely to deliver a large improvement. They also do not rule out richer
features becoming more useful after they change the policy's data distribution.
