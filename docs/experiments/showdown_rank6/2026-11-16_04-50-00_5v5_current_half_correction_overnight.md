# 5v5: controlled D1 pilot and current-belief half-mixture correction

## Aim and sequence

User authorized a bounded controlled D1 pilot followed by a tested indefinite
neural-correction run on existing GPU B. GPU A remains stopped. No rentals or
artifact deletion. All large caches stay on the VM; laptop mirrors are small.

1. Finish finite D1 timings, then an eight-trajectory-per-seat pilot with exact
   compatible-hand integration, independent scoring seeds and hybrid-rollout
   action controls. Shared opening stored in RAM. Construction capped at45min;
   an unfinished sample is descriptive, with no fixed-N confidence interval.
2. Validate learned backups against direct network/tree calculations, test
   zero correction against the current-belief half oracle, test CUDA paths,
   collection, fitting, checkpoint reload, and tune batches.
3. Cold-start indefinite learning; periodic controlled evaluation vs hybrid152k.
   The hybrid supplies no training target or action proposal.

## Critical algorithm distinction

The prior modified CFR-AVG shortcut failed the restricted-game oracle audit.
It is **not reused**. Here the frozen network predicts conditional values at
the current PBS; current opponent counterfactual mass converts these to backup
values. There is no temporal difference of network values and no multiplication
of approximation errors by the iteration count.

This is a current-belief (CFR-D-style) local value backup. We retain the existing
pre-update linear iterate sampling and matching average-policy belief handoff
for whole-block deployment. Local labels use the final average local profile
with fresh model values. This is an explicit experimental combination, not a
claim to reproduce ReBel or to prove safe resolving.

**Zero correction is the current-belief half-mixture policy.** It differs from
the recent deterministic policy whose continuation action is chosen at average
beliefs and then contracted exactly with current factors. A fresh round-zero
score is therefore measured; the historical50.674%/50.404% is contextual only.
The half-mixture baseline uses the PBS and blockers; it is not a constant.

## Learning recipe

- Four-ply opening; two-ply early/middle; four-ply at<=20 remaining raises;
  complete terminal solves at<=12. Retain the entire sampled block.
- 512 opening/local CFR updates; neural residual refresh every4, with fresh
  exact baseline, projection and counterfactual masses on every update.
- Zero output-layer initialization; fixed-seat P1/P2 heads, existing augmented
  density inputs plus exact CALL and half-mixture features. No architecture sweep.
- 4,096 exploratory self-play episodes/round; existing0.25 exploration.
- Capture current leaf queries independently of play RNG. No invented labels
  at interior plies where the network is never queried.
- Query teacher1024 updates, full terminal512; budget up to900s and approximately
  half collection time. Protect50% opening-frontier,30% early-search-frontier,
  20% later-search-frontier compute. Breadth across keys before repeated work.
- 200k protected replay, half ordinary root labels/half query labels, persistent
  Adam1e-4. Belief-weighted Huber loss with10% counterfactual hand-weight floor.
  Up to16k fitting updates with held-out public-history selection/early stopping.
- Round0 and first fitted round evaluated, then at least6x previous evaluation
  time in training (minimum30min).64 trajectories/seat with independent4096-rollout
  action controls and fixed unit coefficient; report individual win CIs.
- Per-round compact model snapshots; rolling replay/optimizer/stage checkpoint,
  bounded retries, pause marker,5GiB disk guard. Resume verification is a gate.

## What would count as useful progress

Fresh frontier labels, accepted fits, and narrowing held-out errors establish
that learning runs; they do not establish stronger play. Compare fresh whole-game
scores with round0, and inspect both seats. D1 sampling uncertainty is distinct
from finite hidden-state approximation. An uninformative D1 pilot must not
consume the whole overnight budget.

## Work log

- Local current-backup tests cover both seats and depths2/4 against a direct
  tree calculation; zero residual matches the current half oracle. Combined
  with block-response tests,14 checks pass.
- The512-update synthetic D1 boundary test took95.41s at two-ply middle. A
  four-ply off-path case had zero sampled support and exposed an empty-summary
  edge case; fixed without changing solver probabilities. It is not a useful
  representative strength or general timing case. Controlled pilot12580 launched.

## Files

- `scripts/pbs_current_half_learning.py`: current-belief solver adapters.
- `scripts/run_pbs_current_half_learning.py`: resumable learner.
- `scripts/pbs_block_d1_eval.py`: independent controlled scorer.
- `artifacts/pbs_current_half_20261116/`: new run, separate from old learners.
- Dashboard remains on port18810 and will show this queue and its live stages.

### 16 November 05:10 UTC: scorer boundary fix and smoke

The first D1 pilot built its shared opening in 12.68 minutes, but stopped at
the first four-ply handoff: the new scorer checked negative child indices,
whereas a depth frontier is a real node with zero outgoing edges. Corrected
the frontier check and added a forced-four-raise regression test (10 response
tests now pass). No score was produced by that failed attempt. Cached attacker
queries remain valid; only the scorer changed. The bounded pilot is restarted.

The neural GPU smoke completed collection, protected labels, fitting and play.
Its tiny held-out sample preferred the initial model, legitimately retaining
empty Adam state. Resume validation now accepts this legitimate state instead
of requiring an accepted fit. Numerical gates explicitly use a nonzero neural
residual even if the smoke rejected its fit. The full learner is still gated.

### 16 November: cached scorer diagnostic repaired

A restarted pilot found a second scorer-only bug: a disk-cached attacker
decision did not load the reach moments needed by the optional support audit.
The audit now explicitly requests those cached moments. A fresh-population
disk-cache replay test passes in both seats. No invalid score is reported.
The neural smoke, resume and GPU numerical/batch gates passed independently.
The repaired pilot precedes learning; passed gates are reused.

## Completed pilot and verified launch (05:50 UTC)

| Defender | Hand-integrated score [95% CI] | Controlled score [95% CI] | Sample variance reduction |
|---|---|---|---|
| P1 | 22.57% [0.78, 44.36] | 33.62% [21.43, 45.81] | 3.2x |
| P2 | 47.72% [26.89, 68.55] | 48.76% [46.27, 51.24] | 70.3x |

Target: the earlier **average-exact half-mixture** policy, with four-ply
opening/two-ply middle, 512 updates. This is not the new learner's round-zero
policy. Attacker: exact fresh-iterate moments, four sampled past hidden states,
all legal D1 raises, no actual scoring draw or private hand supplied. Maximum
unsupported scoring mass was zero in these trajectories, which is a support
check, not an accuracy guarantee for the four-state approximation.

The successful pass took **21.29 minutes**, including
**12.67 minutes** for the shared opening. It reused
valid attacker queries from the two failed scorer attempts, so this is not
a fully cold end-to-end cost. Both failed attempts and their fixes are logged
above. Controls added **1.11 seconds**. The unit
coefficient was fixed in advance, not fitted to these eight scoring outcomes.

The result is a warning about P1 vulnerability despite good fixed-hybrid
scores. Eight trajectories cannot characterize the variance gain reliably;
the intervals use a normal approximation and omit attacker approximation error.
No exploitability claim is made. Further D1 evaluation is not queued tonight.

![Controlled D1 pilot](../../figures/pbs_block_d1_pilot_20261116.png)

### Learner checks and sequence

18 local tests pass. The GPU smoke completed collection, deeper query labels,
fitting, controlled play and checkpoint reload. Direct learned backups agree
with independent tree calculations within 2.3e-7; graph/eager policies agree
exactly at the tested depths. Eighteen batch cases swept through128, choosing
`{"2:20": 4, "2:36": 16, "4:49": 64}`. The last valid cold fit may be retained; rejected fits keep
the exact zero-correction fast path on both continuation and resume.

The production worker launched at05:47 UTC. It first measures its own
zero-correction baseline, then collects4096 episodes and deeper protected
frontier labels per round, fits with persistent Adam, and repeats indefinitely.
Periodic controlled evaluation uses hybrid152k only as a held-out opponent.
No search is restarted inside a retained block. The former modified-CFR-AVG
finite difference is not used. Logs, scores and round snapshots are automatic.

### Production verification — 2026-11-16T05:56:13Z

Worker 17364 is live on CUDA, checkpoint exists, and the real512-update opening has advanced through [96, 128, 160]. This is the initial baseline evaluation; first collection/fitting follows in the same tested indefinite learner process. The coordinator alone is not the verification. 67.3GiB disk free. Dashboard: http://localhost:18810.

### Round 0 evaluation — 06:13 UTC

P1 **51.267% [50.269, 52.266]**; P2 **49.955% [49.533, 50.377]** against hybrid152k, 64 trajectories/seat. Fixed unit action-control coefficient; 25.8 minutes. This is not exploitability.

![Learning, controlled seat scores and supervision](../../figures/pbs_current_half_20261116.png)

### Learning round 1 — 07:42 UTC

Cumulative training 1.49 h; replay 2,336 PBSs. Protected query labels this round: 175. Held-out weighted RMSE 0.23560 → 0.17216; selected fitting step 600. Prediction error is against current search teachers, not ground truth.

Query provenance: `{"rows": 12089, "stratum": {"0": 4089, "1": 4800, "2": 3200}, "source_ply": {"0": 4089, "4": 4800, "6": 3010, "8": 190}, "query_ply": {"4": 4089, "6": 4131, "8": 2773, "10": 987, "12": 109}, "query_kind": {"0": 6041, "1": 6048}, "query_phase": {"0": 6013, "1": 6076}}`. Detailed per-seat/source metrics are in `summary.json`.

### Round 1 evaluation — 08:18 UTC

P1 **51.226% [50.330, 52.123]**; P2 **49.301% [48.815, 49.787]** against hybrid152k, 64 trajectories/seat. Fixed unit action-control coefficient; 35.3 minutes. This is not exploitability.

### Learning round 2 — 09:59 UTC

Cumulative training 3.18 h; replay 4,546 PBSs. Protected query labels this round: 159. Held-out weighted RMSE 0.24501 → 0.22738; selected fitting step 3000. Prediction error is against current search teachers, not ground truth.

Query provenance: `{"rows": 12091, "stratum": {"0": 4091, "1": 4800, "2": 3200}, "source_ply": {"0": 4091, "4": 4800, "6": 3178, "8": 22}, "query_ply": {"4": 4091, "6": 4239, "8": 2727, "10": 1012, "12": 22}, "query_kind": {"0": 6043, "1": 6048}, "query_phase": {"0": 6048, "1": 6043}}`. Detailed per-seat/source metrics are in `summary.json`.

### Learning round 3 — 11:40 UTC

Cumulative training 4.85 h; replay 6,769 PBSs. Protected query labels this round: 158. Held-out weighted RMSE 0.22370 → 0.21333; selected fitting step 400. Prediction error is against current search teachers, not ground truth.

Query provenance: `{"rows": 12089, "stratum": {"0": 4089, "1": 4800, "2": 3200}, "source_ply": {"0": 4089, "4": 4800, "6": 3093, "8": 107}, "query_ply": {"4": 4089, "6": 4091, "8": 2996, "10": 857, "12": 56}, "query_kind": {"0": 6041, "1": 6048}, "query_phase": {"0": 6028, "1": 6061}}`. Detailed per-seat/source metrics are in `summary.json`.

### Learning round 4 — 13:19 UTC

Cumulative training 6.51 h; replay 8,982 PBSs. Protected query labels this round: 149. Held-out weighted RMSE 0.19911 → 0.19577; selected fitting step 1200. Prediction error is against current search teachers, not ground truth.

Query provenance: `{"rows": 12095, "stratum": {"0": 4095, "1": 4800, "2": 3200}, "source_ply": {"0": 4095, "4": 4800, "6": 3056, "8": 144}, "query_ply": {"4": 4095, "6": 4196, "8": 2949, "10": 770, "12": 85}, "query_kind": {"0": 6047, "1": 6048}, "query_phase": {"0": 5999, "1": 6096}}`. Detailed per-seat/source metrics are in `summary.json`.

### Round 4 evaluation — 13:54 UTC

P1 **51.298% [50.440, 52.156]**; P2 **49.752% [49.247, 50.256]** against hybrid152k, 64 trajectories/seat. Fixed unit action-control coefficient; 34.6 minutes. This is not exploitability.

### Learning round 5 — 15:37 UTC

Cumulative training 8.22 h; replay 11,256 PBSs. Protected query labels this round: 156. Held-out weighted RMSE 0.19401 → 0.19277; selected fitting step 600. Prediction error is against current search teachers, not ground truth.

Query provenance: `{"rows": 12095, "stratum": {"0": 4095, "1": 4800, "2": 3200}, "source_ply": {"0": 4095, "4": 4800, "6": 3065, "8": 135}, "query_ply": {"4": 4095, "6": 4052, "8": 2854, "10": 1032, "12": 62}, "query_kind": {"0": 6047, "1": 6048}, "query_phase": {"0": 6061, "1": 6034}}`. Detailed per-seat/source metrics are in `summary.json`.
