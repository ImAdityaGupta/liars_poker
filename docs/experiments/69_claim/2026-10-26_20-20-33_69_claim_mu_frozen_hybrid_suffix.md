# Mu: two P1 decisions with frozen hybrid S1 continuation

**Final review, 27 October:** Mu is archived and its GPU is stopped. The
[matched mu11/M10 comparison](2026-10-27_04-38-24_69_claim_mu11_m10_matched_final_review.md)
uses 524,288 games per cell: optimized-first + own-D1 P1 wins are **48.9804% for
mu11 versus 48.8243% for M10**, a paired **+0.1561 percentage points
[+0.0275, +0.2846]**. A modest improvement, with a flattening late trajectory.
Mu12 also completed its 4k solve before the pause; its responder column remains
partial. The report covers preserved artifacts, timings and the smaller laptop
backup. Earlier running/pending statements below describe their dated checks.

## Question and hypothesis

Does reoptimizing P1's first two decisions with the learned hybrid suffix improve
on complete hybrid P1 and on the earlier B-continuation approach? M's early
policy was optimized assuming B later. Mu replaces that continuation with S1,
the frozen hybrid average policy at update **13,500**. The hypothesis is that
improved later play changes which early bids are worthwhile. No improvement is
assumed before measurement, and these attacker scores are not exact exploitability.

## Frozen policy and menu

- S source: `artifacts/cfr69_hybrid_both_20261026/snapshots/00013500i`.
- P1's opening and first response are learned tabularly; from its third decision
  onward it follows the frozen `average_policy` P1 network.
- Initial P2 continuation menu: **B2, J2, full S2, full D1(S1), exact CALL**.
- Full S2 includes its second-decision table at the three-claim cut. Using only
  its neural network there would define the wrong opponent.
- Each later iteration adds full receding D1(mu_i), which replans at every P2
  decision using the target P1 policy and its induced ranges. No cheap B fallback.
- P2 chooses a continuation by public history and its own hand, without seeing
  P1's hand. P1's suffix is always S1; B/J/S are opposing menu options.

## Baseline first, then an expanding menu

1. Build the full D1(S1) continuation column, targeting complete hybrid P1.
2. Hold P1's two early tables fixed and optimize P2's first response with that
   column. This is one-player backward induction, not an additional CFR solve.
3. Replay optimized first response + frozen D1(S1) on **65,536 fresh deals**.
   Report P1 wins and its 95% sampling CI. This is point zero of the main graph.
4. Evaluate S1 against B2/J2/full S2/ordinary own D1; build B/J/S columns.
5. Train mu01 using all four stored columns plus exact CALL; evaluate it.
6. Build D1(mu01)'s column, measure mu01 with optimized first response + own D1,
   add this column, and train mu02. Repeat automatically.

The baseline column is reused for training. Each later iteration needs just its
one new responder column. Old columns remain valid because P1's suffix stays
frozen. Historical M10+B values cannot be replaced with S-suffix values and
still be described as M10+B.

## Compute and storage

Dedicated VM **57859537**, RTX 5090 / Ryzen 5950X / 64 GB RAM / 150 GB disk,
$0.56167/hour. Direct SSH `115.79.58.131:25028`. Protected original trainer
**55757575** continues rho independently.

Every column covers **52,394 three-claim histories × 14,160 compatible ordered
hand pairs**, using 16 rollout replicates. Float16 storage is about **1.38 GiB
per column**. Eight workers share a dynamic task queue; 32 histories per task,
fetch batch 512, GPU random draws, FP32 inference, native D1 scoring and cached
probability queries. Immediate calls are evaluated exactly.

Dense blocks now have completion markers and hashes written after flushing
their values and first actions. Restart verifies input identity and completed
blocks, then recomputes unfinished blocks. Changing frozen inputs is rejected.
This addition is deployed only to the mu worker, not over rho's active process.

CFR+ reuses `NestedTableCFR`: **2,000 updates per meta iteration**, first 1,000
with 2 × 32,768 deals per player per update, next 1,000 with 3 × 32,768. Regret
increments aggregate before nonnegative clipping. Linear average strategies are
exported every 500 updates; checkpoints every 100. Each new menu starts a fresh
solve, with S's actual P1 prefix as the fallback for unvisited rows and no fake
average counts. No root gadget or Brown weakening is used here.

Final own-D1 and fixed-opponent evaluations use 65,536 games; intermediate
checkpoints use 16,384 games against their own D1. These curve evaluations run
after each CFR stage. The stronger main diagnostic appears only after the next
responder column finishes. CIs describe independent-deal sampling uncertainty,
not rollout-table error or optimization bias.

## Artifacts, dashboard and operation

- VM workspace: `/root/liars_poker`.
- Run directory: `artifacts/cfr69_mu_meta_20261026`.
- Dashboard: **http://localhost:18802** through `scripts/tunnel_cfr69_mu_dashboard.ps1`.
- Runner: `scripts/run_cfr69_mu_meta.py`; tmux session `cfr69_mu`.
- Dashboard: `scripts/monitor_cfr69_mu.py`; tmux session `cfr69_mu_dashboard`.
- Status/progress: `status.json`, per-column `progress.json`, `events.jsonl`.
- Policies: `solve_muXX/snapshot_02000/{opening.npy,response.npy}` plus frozen
  S's suffix. These files jointly define the playable P1 policy.
- Strong diagnostic: `evaluation_muXX/optimized_early_d1/metrics.json`.
- Initial hybrid diagnostic: `evaluation_s/optimized_early_d1/metrics.json`.
- Stage logs and menus are retained. No automatic deletion of experiment files.

The runner continues through later meta iterations. A `STOP_AFTER_STAGE` file
requests a clean stage-boundary stop. Storage gates wait for space. Because the
current CFR loader keeps all value columns on the GPU, a conservative capacity
gate eventually waits for a larger-memory loading strategy; it does not silently
drop old responders. With four initial stored columns, several iterations fit
comfortably before that gate becomes relevant.

## Validation and results

The preceding builder checks covered both seat orientations, native D1 choices,
range calculations, matched rollout values and full S2's boundary table; see the
[machine and port report](2026-10-26_18-00-00_69_claim_mu_port_and_machine_benchmarks.md).

Launch checks exercise partial dense-column recovery, CFR update/export/checkpoint
recovery, the new backward-induction diagnostic against the independent older M
audit, and whole-game B/J/S/D1/optimized-D1 evaluations. Synthetic continuation
values used for wiring tests live only under `smoke/synthetic`; the production
runner never reads them. Equivalent tied actions are compared by objective value
rather than requiring matching tie-breaking.

At launch, production results were pending. The **27 October outcome review
below** now records S's baseline, mu01–mu06 final scores and mu01–mu05 stronger
diagnostics, with CIs. Saved evaluation directories and the dashboard retain
the full checkpoint curves.

### Launch, 26 October 20:23 UTC

The dedicated runner and dashboard are live. A production check observed
**224 / 52,394** D1(S1) histories completed, **83% GPU utilization**, approximately
13.4 GB GPU memory occupied and 148.5 GiB disk free. This early observation is
not a full-column throughput estimate. The original rho machine was not changed.

The completed wiring check took **15.07 seconds** on its final pass. Resume
reused four of eight test histories and reproduced the values exactly. CFR
checkpoint recovery passed; optimized action values agreed with the independent
older M audit (including equivalent floating-point ties); all six evaluation
paths ran. The browser-script check passed for empty/live state, populated
graphs, numerical scores and confidence intervals. An initial launcher issue
was corrected: tmux's prefix matching mistook the dashboard session for the
training session, so session checks now use exact names.

Main pipeline: `column_d1_s` -> S1 optimized-first diagnostic -> S1 controls ->
`column_b/j/s` -> mu01 CFR/evaluations -> `column_d1_mu01` -> own optimized-first
diagnostic -> mu02. No manual intervention is required between normal stages.

## Outcome review — 27 October

This updates the launch-only results section above using existing dashboard
and saved evaluation data. **Mu01–mu06 have completed their 2,000-update solves**;
the runner is building **D1(mu06)'s continuation column**, after which its
optimized-first diagnostic will become available. S1 remains the frozen
continuation throughout. Every row below is **P1 wins**; higher is better.

### Main diagnostics

65,536 evaluation games per reported cell; brackets are 95% sampling CIs.
The stronger column optimizes P2's first decision and then uses the target's
own frozen full D1. It is not a two-decision optimized P2 attack.

| Policy | Own fresh D1 | Optimized first response + own D1 | CFR solve minutes |
| --- | --- | --- | ---: |
| Frozen S1 baseline | 48.595% [48.275, 48.916] | 46.861% [46.548, 47.174] | — |
| MU01 | 48.126% [47.793, 48.459] | 46.691% [46.368, 47.013] | 5.20 |
| MU02 | 48.896% [48.560, 49.232] | 48.557% [48.224, 48.890] | 5.34 |
| MU03 | 49.004% [48.666, 49.342] | 48.672% [48.335, 49.010] | 5.34 |
| MU04 | 49.016% [48.677, 49.354] | 48.637% [48.296, 48.978] | 6.98 |
| MU05 | 49.043% [48.705, 49.381] | 48.852% [48.511, 49.192] | 6.35 |
| MU06 | 49.076% [48.739, 49.412] | Pending | 5.48 |

### Fixed opponents

| P1 policy | Against B2 | Against J2 | Against complete S2 |
| --- | --- | --- | --- |
| Frozen S1 | 50.062% [49.782, 50.342] | 53.043% [52.767, 53.319] | 49.858% [49.580, 50.136] |
| MU01 | 50.593% [50.308, 50.879] | 53.521% [53.246, 53.797] | 50.137% [49.851, 50.423] |
| MU02 | 50.289% [50.003, 50.574] | 52.946% [52.671, 53.220] | 49.870% [49.585, 50.155] |
| MU03 | 50.187% [49.903, 50.472] | 52.869% [52.595, 53.143] | 49.842% [49.557, 50.127] |
| MU04 | 50.197% [49.913, 50.482] | 52.877% [52.603, 53.150] | 49.756% [49.471, 50.041] |
| MU05 | 50.172% [49.887, 50.456] | 52.866% [52.593, 53.139] | 49.803% [49.518, 50.088] |
| MU06 | 50.151% [49.867, 50.435] | 52.729% [52.456, 53.002] | 49.714% [49.430, 49.998] |

### Interpretation

The optimized-first diagnostic rises from **46.861% for S1** to **48.852% for
mu05**, a **1.990 percentage-point** difference in the point estimates. Mu01
does not improve that baseline; the main jump arrives at mu02, followed by
smaller fluctuations/gains. Do not claim every consecutive iteration improves
significantly: the marginal CIs overlap, and a paired difference interval has
not been computed in this review. Mu06's own stronger score is still pending.

The observed CFR solves take **5.2–7.0 minutes** each. These times exclude
continuation construction and evaluation and are not full meta-iteration times.
The improvements provide evidence that reoptimizing early play helps make use
of S1's suffix; they do not isolate whether S1 is intrinsically stronger than B
or certify exact exploitability. Cross-series comparisons need matched attackers.

[Archived evidence](../../data/experiment_monitor_review_20261027/mu_18802.json)
contains final scores, every 500/1,000/1,500/2,000 checkpoint diagnostic, stage
events and column metadata for this review. Intermediate curves use 16,384
games, final curves use 65,536. The smaller-sample checkpoints must not be
mistaken for equally precise final evaluations. No training settings or jobs
were changed to prepare this update.

## Schedule increase: mu08 onward, 27 October

The user requested **4,000 CFR+ updates per future mu round**. Mu07 had already
finished its 2,000-update solve when inspected. The runner paused cleanly after
its final evaluation, then resumed with a versioned schedule override:

| Rounds | Updates 1–1,000 | Remaining updates | Final published policy |
| --- | --- | --- | --- |
| mu01–mu07 | 2 × 32,768 deals/player/update | 1,000 × 3 × 32,768 | `snapshot_02000` |
| **mu08 onward** | **2 × 32,768 deals/player/update** | **3,000 × 3 × 32,768** | **`snapshot_04000`** |

This increases total deals/player/solve from **163,840,000 to 360,448,000**,
or **2.2×**. Recent 2k solves took 5–7 minutes, giving a rough **12–15 minute**
projection for 4k; growing menus and changing play can alter this. Continuation
columns are unchanged and do not need rebuilding for this schedule change.

Snapshots remain every **500 updates**, checkpoints every **100**. Intermediate
own-D1 evaluations use **16,384 games**; the final **4,000-update** policy gets
**65,536 games** against each fixed opponent and own D1. The subsequent new
responder column and optimized-first diagnostic both target that 4k policy.
Completed mu01–mu07 policies, their responders and scores remain tied to 2k.
**Rho remains at 2,000 updates**, with its existing 2×1,000 then 3×1,000 schedule.

Implementation: `scripts/cfr69_mu_schedule.py` reads
`artifacts/cfr69_mu_meta_20261026/solve_schedule.json`. Each round pins its
`solve_plan.json`; conflicting existing schedules are rejected. The original
`config.json` records launch settings, while the dashboard's details expose
the override and active round plan. Dashboard progress/curve endpoints now use
the actual round target and scored snapshot, removing hardcoded 2,000 labels.

Validation passed for historical 2k routing, future 4k routing, root totals,
and invalid-schedule rejection; the refreshed dashboard passed its DOM,
numerical score, graph and CI checks. No learning kernel or rollout algorithm
changed. Previous runner/dashboard copies are retained in the run directory.
