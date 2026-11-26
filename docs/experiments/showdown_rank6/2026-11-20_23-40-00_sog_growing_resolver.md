# Deterministic growing-tree resolver with recursive value learning

[Interactive algorithm explainer](../../explainers/sog_growing_resolver.html):
tree growth, CFR+ averaging, the handoff gadget, recursive supervision, and how
each compute budget changes the algorithm. Based on the launched recipe below.

Dashboard clarification (21 November): benchmark lines now separate the 32- and
64-update sweeps. Previously joining them caused a misleading discontinuity near
batch 32. Production teacher batch cap remains 64; no training setting changed.

## 21 November 03:16 UTC: scale, throughput and first learning review

Read-only review; learner remains running with the same recipe. Rounds 0–3
completed fitting; round 4 is generating teacher labels. Evidence was copied to
`artifacts/sog_explainer_browser/review_events.jsonl` and `latest_state.json` on
the laptop; `analyse_progress.py` summarizes completed rounds only.

### Coverage and cost

Four completed rounds used 64 public self-play trajectories and generated 3,751
teacher records, leaving 2,464 unique exact-input PBSs in replay. Each public
trajectory integrates compatible private hands; each PBS target contains both
246-hand value vectors. These are not comparable to 64 sampled private deals.
Conversely, the hybrid's 8M/update budget counted intended traversal edges, not
8M complete games. The current distinct-PBS coverage is nevertheless small.

| Component | Four-round total | Typical round |
|---|---:|---:|
| Self-play collection, including opening | 29.3 min | 5.9–9.4 min |
| Independent teacher labeling | 87.7 min | 20.2–23.0 min |
| Network fitting | 27.3 sec | 6.5–7.1 sec |
| Learning subtotal | 117.5 min | 28.3–30.9 min |

Completed production evaluation panels additionally took 26.6 minutes, excluding
the separately shared evaluation opening solves. Teacher labeling is about 75%
of learning time. Increasing fitting steps would not address that bottleneck.

**The batch cap does not describe realized batches.** Across 466 teacher batches,
median batch was 6; only one reached 64. Batches smaller than 8 consumed 75% of
teacher solve time. The pool is fragmented by latest claim and actor. Large
batches also predominantly occur in cheaper late states, so cross-bucket timings
cannot establish a causal batching speedup.

| Teacher type | Labels | Batches | Median batch | Total solve time |
|---|---:|---:|---:|---:|
| Neural-boundary trees | 1,969 | 385 | 5 | 83.8 min |
| Terminal trees | 1,782 | 81 | 20 | 2.55 min |

Neural-boundary solves take 97% of teacher solve time. Their median tree has
4,795 edges; every label entails 512 final CFR+ updates, growth, both players'
private hands and repeatedly refreshed neural leaves. This is substantial search
per retained training example. The measurements do not separate neural inference
from non-neural backup and graph setup inside those solves; a kernel-level
attribution would require further profiling.

Only 114 records came from visited anchors versus 3,637 from search frontiers
(3.0% / 97.0%). The nominal half-anchor quota is only a ceiling: few anchors are
available. Exact-PBS repeats refresh prior labels and are deduplicated in replay;
they should not be counted as entirely new coverage or assumed wholly wasted.

### Strength and fitting

| Round | Opponent | P1 win rate, 95% CI | P2 win rate, 95% CI |
|---|---|---:|---:|
| 0 | H152 | 47.10% [43.24, 50.95] | 47.53% [44.50, 50.56] |
| 2 | H152 | 48.15% [46.18, 50.11] | 48.23% [45.76, 50.71] |
| 0 | Own actual-policy D1 | 41.72% [38.46, 44.98] | 41.93% [38.87, 44.99] |

H152 point estimates improved slightly, but these panels do not establish an
improvement. Own-D1 gap at round 0 is 16.35 percentage points; the next scheduled
own-D1 measurement follows round 4. This is not evidence of surpassing hybrid.

Latest fit: training RMSE 0.1123 versus held-out 0.3810. Round 1 fitting slightly
worsened held-out error (0.4164 to 0.4174); rounds 2 and 3 improved their respective
before/after errors. The replay and holdout change between rounds, so a curve of
their raw errors is not a fixed-dataset convergence test. The large train/holdout
gap motivates broader relevant coverage and investigation of target variation,
not simply more fitting steps.

Priority suggested by this review: improve the expensive teachers' realized
batch sizes and distinct-PBS coverage together, separating collection and
teacher scheduling. A larger, balanced candidate pool and reusable search
workspaces merit investigation. Simply raising the cap above 64 cannot fix a
median neural-boundary batch of 5. No schedule or solver changes made here.

## Objective and status

User authorized pausing the repaired-GSG evaluation, implementing correctness
and speed checks, and preparing an overnight learning experiment. This is a
**new SoG-inspired agent**, not a claim to have reproduced Student of Games.
Implementation and validation are in progress; no playing-strength result yet.

Goal: improve a complete 5v5 six-rank policy, while making actual-policy D1
queries practical. Hybrid152k and canonical A011 are frozen evaluation opponents,
not training objectives. Preserve all previous results and checkpoints.

## Policy construction

The frozen network and numerical recipe determine one average behavioral policy
at each decision. Sample the game action from that distribution; do not sample
a secret CFR iterate. The query interface takes public history and a resolving
summary, never a scoring posterior or actual private hand.

Carry our own hand reach and an opponent counterfactual-value vector after our
action, **before** the opponent's next action. The next auxiliary solve is
anchored at that preceding public state. Keep the opponent's alternative actions
available. Select our action at the actual reached descendant. Do not condition
the opt-out vector on the observed opponent action using its guessed range.

The virtual opponent can terminate for its stored value, or enter. Its follow
probabilities induce the new opponent range. Follow mass is not normalized away.
The first implementation uses full private support and an unregularized gadget.
Export opponent best-response values in the final frozen-leaf game. These are
exact only for terminal trees. Learned-leaf and finite-solve errors prevent a
claim of globally safe improvement.

## Growth and solver settings (initial validation defaults)

| Setting | Initial implementation |
|---|---|
| Algorithm | Alternating CFR+, linear own-reach averaging |
| Initial tree | Two full plies, all legal actions |
| Growth | Two passes, 16 updates/pass, at most 4,096 extra edges |
| Selection | Average joint reach plus 1% uniform frontier exploration floor |
| Maximum depth | Eight plies |
| Final solve | 256 updates initially; benchmark before production choice |
| Growth reuse | Retain regrets; restart averaging after topology changes |
| Terminal solving | All remaining actions when at most ten raises remain |
| Leaf model | Frozen A011 initialization, exact CALL baseline + learned residual |
| Neural refresh | Every update initially; separately measure refresh4 |
| Inference chunk | 16,384 maximum; sweep actual batching |
| Precision | Float32 highest matmul precision; float64 independent tests |
| Private support | Full; no opponent-mass truncation in initial safety tests |
| Batch size | To be selected by measured GPU sweep, including high candidates |

The published SoG uses simultaneous updates, PUCT/policy-guided expansion, a
modified range-mixing gadget and outcome plus recursive-query supervision.
This first version differs explicitly: no policy head/PUCT, alternating updates,
unregularized gadget, two-ply expansion units, and final-phase averaging reset.
Reference: <https://arxiv.org/html/2112.03178v2>.

## Training plan

Generate ordinary self-play queries and actual search-frontier PBS queries.
Independent local solves supply per-hand targets at the exact saved inputs;
their own frontier queries enter a bounded recursive queue. Separate generation,
teacher budget, model version and replay age in logs. Train a persistent Adam
optimizer on both heads; no exploitation training against the evaluation bots.
Proposed allocation: roughly equal label-generation compute for ordinary and
frontier queries, with about 10–15% total GPU time reserved for evaluation.
Final training settings and measured throughput will be recorded before launch.

## Required gates

1. Terminal backup agrees with independent extensive-form enumeration.
2. Gadget enters and terminates with the correct chance/hand weights; finite
   solves preserve the reference opponent BR bound in small terminal cases.
3. Retained regrets, new nodes and averaging have explicit tested semantics.
4. Batch versus single, repeated-query and CUDA-graph parity.
5. Real 5v5 network, both seats, full decision/handoff, peak-memory and speed sweep.
6. No hidden scoring cards, private search seeds or opponent action posterior
   enter construction. Freeze model identity for an entire evaluation game.
7. Actual-policy D1 uses queried target rows, never hybrid as a substitute.

## Evaluation and runtime discipline

Frequent independent matches against hybrid152k, periodic A011 matches, and an
actual-policy D1 timing gate. Preserve action-control variance reduction where
valid. Confidence intervals exclude attacker approximation error. No assumption
that a weak surrogate preserves ordering. D1 counts and budgets must be explicit.

Shared opening solves are versioned by model and recipe. Do not repeat an opening
for every deal. Batch equal-topology roots; chunk leaf inference without building
leaf-by-hand-by-hand tensors. Bound persistent caches. Resume from atomically saved
model/optimizer/replay/RNG state. No new artifact deletion is authorized here.

## Work log

- Evaluation coordinator 220711 suspended; PAUSE marker requests worker230195
  finish/save its current game. Old worker82989 remains suspended and untouched.
- New isolated implementation: `scripts/pbs_sog.py`; independent tests:
  `tests/test_pbs_sog.py`. Existing repaired GSG source is unchanged.

### 21 November 00:10 UTC: implementation and finite gates

The previous worker finished its last trajectory and exited. Coordinator220711
is suspended. Its final saved scores are in
`docs/data/pbs_repair_paused_scores_20261120.json` and the updated
[handoff-repair report](2026-11-20_04-20-00_gsg_handoff_repair.md).
Nothing was deleted. These remain restricted-attacker measurements, not full D1.

Twelve tests pass on the VM: independent terminal enumeration, both protected
seats, gadget chance/follow weights, growth/averaging semantics, repeat and batch
queries, CUDA graph parity, neural leaf parity, sibling-solve reuse, and D1
against independent scalar hand enumeration for both seats.

Two isolated smoke learning rounds completed, including an actual process
restart between rounds. Each generated48 labels, fitted both heads, saved
model/Adam/replay/RNG, and retained prior evaluation results. Round0 also ran
hybrid and actual-policy D1 matches. Its16-update policy and tiny sample sizes
are **software checks, not playing-strength evidence**.

#### Measured speed, before final numerical guard restoration

All timings are on the existing RTX5090, highest matmul precision, refresh1.
The first sweep used32 updates, all legal two-ply trees, and batches1–32.
The extended sweep used64 updates and batches32/64/128.

| Latest claim index | Batch |64-update solve seconds | PBS/s | Peak allocated GiB |
|---|---:|---:|---:|---:|
| Opening |32|3.485|9.18|2.38|
| Opening |64|6.281|10.19|4.10|
| Opening |128|11.450|11.18|7.84|
|20|32|1.819|17.59|1.49|
|20|128|5.712|22.41|3.97|
|40|32|0.808|39.60|0.78|
|40|128|1.929|66.35|1.77|

These rates exclude setup (about0.35–1.3s here); they are not per-game rates.
At batch1/opening, combining neural work across claim groups reduced32-update
time from1.855s to0.540s, and setup from3.298s to0.707s. At claim40/batch32,
the same change reduced32-update time from1.028s to0.405s. Larger independent
batches further amortize work, provided there are enough queued matching roots.
No10× whole-training improvement is claimed from these measurements.

Changes: batch the neural trunk across latest-claim groups; retain grouped exact
CALL contractions; avoid allocating the unused triangular half-mixture baseline;
reuse one anchor solve for every opponent sibling raise; share the opening across
games and evaluation opponents; keep bounded CPU policy caches. D1 still queries
the actual policy, with no cheaper substitute and no private-iterate population.

#### Numerical gate caught a missing protection

The full production model on sparse beliefs revealed that tiny differences in
leaf matrix multiplication could become visibly different action probabilities
after regret matching. The new implementation had centered updates but had
omitted the existing rectangular solver's probability-sum correction and its
eight-machine-epsilon relative roundoff guard. Both have now been restored,
including the gadget update. Float64 comparisons and the independent tests are
being rerun. No long learner was launched through this failed gate.

#### Data and algorithm scope

Queries include reached solving anchors and final-average search frontiers.
Up to half the label quota is reserved for reached anchors when available;
unused quota goes to frontier queries, without duplicating scarce anchors.
Recursive teacher frontiers are retained for future rounds. Every target is
from an **ungadgeted** solve at its saved PBS; gadget opt-out payoffs never become
ordinary value labels. Exact-input hashing groups duplicates for train/holdout.
This is bootstrap search supervision, not terminal-outcome TD supervision.

Teacher batches share a selected tree within each batch, so growth allocation
can depend on the batch composition. Single-position deployed policy queries
are deterministic and independent of evaluator query order. Full fixed-topology
batch/single parity is tested; identical selected growth across different batch
compositions is not claimed.

Dashboard: <http://localhost:18811>. Runtime gate and smoke artifacts are separate
from the production learner. Production settings and launch status follow below.

### 21 November: production gate and second batching improvement

The restored numerical update passed all12 tests and the production-network
float64 comparison. Float32 leaf differences were at most1.1e-11 in CF units;
after eight updates the largest probability differences were0.000305 and0.000109
for the two actor cases. These are numerical parity measurements, not a promise
of bit-identical long solves across different matrix batch shapes.

Before the additional CALL batching, the grown opening took105.34s for4,096
updates on6,647 edges. It is shared across games and both evaluation panels.
At claim index20,512-update grown teacher batches took31.95s/16 positions,
53.88s/32, and95.51s/64; peak allocations were3.45/5.26/9.26GiB.

The first frozen-policy check used A011's value network with the new resolver,
**not the canonical A011 playing policy**. No new fitting had occurred.

| Opponent | Our seat | Trajectories | Our win rate [95% CI] |
|---|---|---:|---:|
| hybrid152k | P1 |8|46.558% [43.910,49.207]|
| hybrid152k | P2 |8|50.486% [49.209,51.764]|
| actual-policy D1 | P1 |8|43.575% [40.130,47.019]|
| actual-policy D1 | P2 |8|43.545% [40.528,46.561]|

Fixed-opponent scoring took235.8s and D1 scoring210.3s, each for16 public
trajectories total, excluding the shared opening. Hands were integrated exactly;
the reported estimates use hybrid-rollout action controls with fixed coefficient1.
The small samples do not establish fine policy rankings. They do establish that
this warm initial resolver has substantial D1 weaknesses: the gap estimate is
12.88 percentage points, and it has not dethroned hybrid. New learning must earn
that improvement. These initial scores are kept separate from the subsequent
optimized implementation's learning scores.

The extra optimization packs exact CALL contractions into bounded batched matrix
multiplications, provided padding is at most2.5x the useful rows. Otherwise it
falls back to per-claim contractions. It never allocates a payoff matrix for
every frontier row. Matched128-update timings, with fused neural inference in
both versions:

| Claim index | PBS batch | Before CALL batching | After | Speedup |
|---|---:|---:|---:|---:|
| Opening |1|2.171s|0.974s|2.23x|
|20|1|1.534s|0.724s|2.12x|
|40|1|0.812s|0.437s|1.86x|
| Opening |32|7.090s|6.166s|1.15x|
|20|32|3.689s|2.918s|1.26x|
|40|32|1.634s|1.191s|1.37x|

Setup also fell, e.g. opening/batch1 from0.965s to0.340s. These gains are on top
of the earlier cross-claim neural batching. No claim of a measured10x whole-run
improvement; the larger structural gain is eliminating the hidden-iterate
population from **this new policy's** D1 construction. This does not accelerate
or replace the semantics of the historical private-iterate agents.

### Continuing learning recipe

| Setting | Value |
|---|---|
| Initial network | Canonical A011, `augmented_density`, width512, exact CALL residual |
| Opening updates |4,096, shared per frozen model/evaluation |
| Later policy updates |512 after growth |
| Teacher updates |512 after growth |
| Growth |2 passes x16 updates,4,096 additional edges, maximum depth8 |
| Terminal cutoff |10 remaining raises; solve the complete terminal tree |
| Neural refresh |1; CALL baseline always recomputed |
| Teacher batch cap |64, grouped by latest claim and actor |
| Neural chunk |16,384 rows |
| Self-play |16 integrated-hand public trajectories/round |
| Label quota |Up to1,024 newly solved PBSs/round; actual count logged |
| Replay |32,768 unique exact-input PBSs |
| Fitting |1,000 steps, batch512, persistent Adam, LR5e-5, gradient norm cap1 |
| Loss |Huber; half uniform per-hand weight, half own posterior weight |
| Heldout |10% exact-PBS hash groups; not independent game-family groups |
| Fixed opponent |hybrid152k,16 trajectories/seat every2 rounds, including round0 |
| Actual-policy D1 |32 trajectories/seat every4 rounds, including round0 |
| Duration |Indefinite; user PAUSE or explicit failure/disk guard stops it |

The first launch uses hybrid and actual-policy D1 only. Canonical A011 matches
remain a follow-up; they need its private-iterate scoring path and must not be
silently replaced with a deterministic approximation.

Local fixed-leaf best-response gaps and mean gadget entry are logged as search
diagnostics. They are not whole-game exploitability certificates. Low gadget
entry does **not** discard a solved policy or restore B/A011 rows.

The launcher locks its output directory, pins solver source hashes, saves
model/Adam/replay/RNG atomically, and records each finished evaluation trajectory.
An interrupted evaluation resumes before the next learning round. Source or
recipe changes cannot silently resume the same scientific run. All artifacts
remain on the VM; no deletion or VM lifecycle change was performed.


### 2026-11-21 00:27 UTC

Learning recipe:

```json
{
  "out": "artifacts/pbs_sog_20261120",
  "smoke": false,
  "updates": 512,
  "opening_updates": 4096,
  "teacher_updates": 512,
  "selection_updates": 16,
  "passes": 2,
  "extra_edges": 4096,
  "refresh": 1,
  "chunk": 16384,
  "terminal_cutoff": 10,
  "games": 16,
  "labels": 1024,
  "batch": 64,
  "fit_steps": 1000,
  "fit_batch": 512,
  "replay": 32768,
  "eval_games": 16,
  "eval_every": 2,
  "d1_games": 32,
  "d1_every": 4,
  "seed": 2026112001,
  "lr": 5e-05
}
```


## Launch verified

2026-11-21T00:47:52Z: worker237136 is alive and advancing. All final checks completed, including the optimized kernel, full growing-tree learning/fitting/scoring smoke and a fresh-process resume. No fixed end time. Dashboard18811; reconnecting laptop tunnel.

Current completed self-play and label progress:

```json
{
  "latest_selfplay": {
    "stage": "selfplay",
    "round": 0,
    "game": 16,
    "games": 16,
    "queries": 679,
    "seconds": 565.9190890560858,
    "solves": 38,
    "cached_guard_entry_mean": 0.5918262723521508,
    "utc": "2026-11-21T00:37:31Z"
  },
  "latest_labels": {
    "stage": "labels",
    "round": 0,
    "completed": 143,
    "requested": 679,
    "batch": 4,
    "last": 30,
    "seconds": 604.2837220071815,
    "solve": {
      "seconds": 12.843455916270614,
      "edges": 4913,
      "nodes": 4058,
      "updates": 512,
      "stages": [
        {
          "edges": 817,
          "added": 2048,
          "updates": 16,
          "selected": 14,
          "ordinary_reach": 2.004974703595508e-06,
          "deviation_reach": 0.0,
          "frontier_ordinary_reach": 7.083672244334593e-06,
          "frontier_deviation_score": 0.0
        },
        {
          "edges": 2865,
          "added": 2048,
          "updates": 16,
          "selected": 16,
          "ordinary_reach": 1.2755406260112068e-06,
          "deviation_reach": 0.0,
          "frontier_ordinary_reach": 2.7459973352961242e-06,
          "frontier_deviation_score": 0.0
        }
      ],
      "terminal": false,
      "entered_leaf_game_gap_mean": 0.012524456717073917
    },
    "utc": "2026-11-21T00:47:35Z"
  }
}
```

Artifacts: `artifacts/pbs_sog_20261120/`: `checkpoint.pt` (resumable), `policy_NNNN.pt` (each fitted network plus recipe/source identity), `events.jsonl`, `matches.jsonl`, `evaluations.jsonl`, `source.tar.gz`, and validation evidence. The checkpoint appears after the first fitting phase. Opening/query caches are recomputable and are not included in policy snapshots.


## 21 November 11:49 UTC: overnight results review

Read-only review: 18 completed learning rounds (0–17), with round 18 collecting self-play at the check. The worker is alive and the event timestamp is current. No recipe changes or new experiments.

![Overnight strength and fitting curves](../../figures/sog_overnight_2026-11-21.png)

Error bars are approximate 95% sampling CIs. Gap CIs combine independent seat standard errors; they exclude attacker approximation error. Held-out PBSs and targets change across rounds.

### Actual-policy D1

| Round | P1 win rate [95% CI] | P2 win rate [95% CI] | D1 gap [95% CI], percentage points |
|---|---:|---:|---:|
| 0 | 41.72% [38.46, 44.98] | 41.93% [38.87, 44.99] | 16.35 [11.89, 20.82] |
| 4 | 37.41% [32.89, 41.93] | 43.26% [40.94, 45.57] | 19.33 [14.26, 24.41] |
| 8 | 41.85% [38.45, 45.25] | 43.99% [41.24, 46.73] | 14.16 [9.79, 18.53] |
| 12 | 38.32% [33.80, 42.84] | 43.87% [40.22, 47.52] | 17.81 [12.00, 23.62] |
| 16 | 40.87% [37.22, 44.51] | 42.73% [40.16, 45.30] | 16.40 [11.94, 20.86] |

No downward gap trend is apparent. Round 16 is essentially unchanged from round 0. P1 remains the weaker side by point estimates. These five checkpoints do not support a claim that continued learning reduced D1 exploitability.

### Fixed-opponent matches

| Round | P1 vs H152 [95% CI] | P2 vs H152 [95% CI] | Seat-average win rate [95% CI] |
|---|---:|---:|---:|
| 0 | 47.10% [43.24, 50.95] | 47.53% [44.50, 50.56] | 47.31% [44.86, 49.76] |
| 2 | 48.15% [46.18, 50.11] | 48.23% [45.76, 50.71] | 48.19% [46.61, 49.77] |
| 4 | 50.14% [45.61, 54.68] | 46.88% [44.29, 49.47] | 48.51% [45.90, 51.12] |
| 6 | 46.27% [43.81, 48.72] | 43.86% [40.96, 46.77] | 45.07% [43.17, 46.97] |
| 8 | 43.95% [39.67, 48.23] | 48.17% [44.76, 51.58] | 46.06% [43.33, 48.80] |
| 10 | 48.47% [45.57, 51.37] | 44.73% [42.04, 47.42] | 46.60% [44.62, 48.58] |
| 12 | 49.48% [46.89, 52.06] | 48.51% [46.16, 50.85] | 48.99% [47.24, 50.74] |
| 14 | 48.65% [44.80, 52.51] | 48.23% [44.48, 51.99] | 48.44% [45.75, 51.13] |
| 16 | 47.27% [44.52, 50.01] | 48.03% [45.57, 50.49] | 47.65% [45.81, 49.49] |

The round-12 recovery after rounds 6–10 is not sustained as a clear improvement over the initial policy. Individual panels are small; do not select a best round from point estimates alone. Round 16 averages 47.65% against H152, below 50% even in its approximate combined sampling CI. No head-to-head evaluation against canonical A011 was completed in this run. A011 network initialization is not the original A011 policy.

### Learning and resource use

Completed rounds: 288 public trajectories, 18,087 teacher records, 10,967 distinct retained PBSs. Sources: 481 visited anchors and 17,606 frontier records.

Target RMSE after fitting fell from 0.389 to 0.314 (19.3% lower). Training RMSE remains around 0.12; latest 0.119. Fitting improved the same-round holdout in 15/18 rounds. This supports learning against the available targets, but not a fixed-dataset 19% improvement or better policy strength.

Time: collection 2.15h; teachers 6.70h; fitting 125s; total learning 8.89h. Completed evaluation panels 2.11h, excluding their shared opening solves. Median learning round 29.4min. No evidence of progressively slower rounds or an overnight stall.

### Interpretation

The system stayed up, produced data and improved fit to its replay targets, but has not demonstrated improved playing strength. Fitting error, target quality, search budgets/topology, handoff approximation and data distribution remain distinct explanations; this run alone does not identify the dominant cause. More data might help, but the overnight result does not justify assuming scale alone will fix it. A frozen-position teacher/target comparison and an inference-budget sweep on the same frozen network would separate parts of this question without committing to another long training run. These are proposed diagnostics only; neither was launched.

Evidence: `artifacts/sog_explainer_browser/overnight_state.json`; reproducible summary/figure: `analyse_overnight.py` in the same folder.
