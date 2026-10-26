# Hybrid suffix improvement: a controlled screen of training recipes

## Status and objective

**26 October 2026. Execution started; see the launch record below.**
The original hybrid run is checkpointed and paused at **3,154** while this
bounded screen uses the 5090. The screen dashboard is
[localhost:18798](http://localhost:18798/); the original dashboard remains on
port 18797. The experiment definitions below distinguish proposed settings
from the measurements recorded in the execution section.

Improve **P1's play from its third decision onward**, holding M10's first two
decisions fixed. P2 has updatable tables at its first two decisions and neural
later play. The main success measure is P1 win rate against its **own fresh
D1 responder**, relative to M10+B and to a matched continuation of the current
recipe. This is a restricted attacker diagnostic, not exact exploitability.

We should try several inexpensive, controlled changes. My first choices are
**averaging, traversal allocation, and regret batch size**. A quick improvement
would be useful evidence; a flat short run only rules out a quick rescue,
not an eventual benefit after longer training.

## Evidence motivating the experiments

The [cross-play and recipe audit](2026-10-26_03-03-13_69_claim_hybrid_crossplay_and_recipe_audit.md)
contains the measurements behind this plan:

- Against the frozen current training P2, O4 improves P1 over B by
  **0.0673 percentage points**, and current regret matching by **0.1143 points**.
  P1's third decision is reached in **8.51%** of those games. Conditional gains
  are therefore about **0.79** and **1.34 points** respectively.
- This demonstrates some suffix learning, but does not establish a fresh-D1
  improvement. The current/O4 comparison also spans 15 training updates; the
  new averaging experiment must remove that confound.
- At hybrid update 2,600, P1's fresh-D1 score is **49.0834%**, versus the paired
  M10+B baseline **49.0788%**: **+0.0047 pp**, 95% CI **[-0.1150, +0.1244]**.
  There is no convincing improvement on the main measure yet.
- P1 average replay has 8M retained records but weight ESS of **1.33M**;
  a 16,384-row fit batch has median weight ESS around **2,982**. This motivates
  better fitting/sampling, not removing mathematically required weights.
- P1's measured post-fit target gap did not shrink relative to the pre-fit
  gap in the recent audit. Targets are noisy and self-referential, so this is
  a reason to test fitting, not proof that the regret updates are wrong.
- D8M's strongest historical improvement was larger traversal updates.
  A late batch-16,384 regret fork helped slightly; more fit steps alone and
  lower LR did not reliably help. O4 and fixed regret LR are already enabled.

B is the selected **D8M O4 average at update 42,752**. Its recipe is a strong
starting point, but was not tuned for this restricted hybrid game. See the
[historical recipe and lessons](../../explainers/69_claim_neural_cfr_plus_recipe_and_lessons.md).

## Why roughly 90:1 roots deserves a test

The controller currently targets about **4M sampled claim edges per seat**.
P1 roots often end before its learned third decision. P2 traversals expand
many early alternatives. At update 2,350 this required approximately
**1.768M P1 roots and 19,821 P2 roots**, while producing **307,583 and 111,496
neural regret records** respectively. P2 also produces tabular regret updates.

This explains the root-count ratio. It does not make equal edge budgets
optimal. In particular, **P1 average-strategy samples are collected during
P2 traversals**. More P2 traversals could improve P1's average coverage as
well as training its opponent. Conversely, cutting P1 traversals could make
its suffix regret estimates worse. We need to measure both effects.

Equal sampled edges are not equal wall time either: at update 2,725, P1 and
P2 traversal took approximately **1.10 s and 0.54 s**. Compare results by
both elapsed time and sampled work.

## Common protocol

1. Save one complete hybrid checkpoint before the screen. All training forks
   start from that same state: networks, optimizer moments, replay, tables,
   random state, and iteration counter. Record its hash. Include an unchanged
   control fork; do not compare only with a moving live run.
2. Keep M10, payoff conventions, exact CALL calculation, action sampling,
   legal-hand/chance weighting and evaluation implementation fixed. Aggregate
   tabular increments before CFR+ clipping. Preserve total-traversal and
   path-inclusion normalization when changing root counts.
3. Use **250 additional updates** for an initial training screen, publish at
   +125 and +250, then extend promising arms to **1,000 additional updates**.
   At the present approximately 2.3-2.6 s/update, control training takes
   10-11 minutes for 250 updates; allow **12-18 minutes including publications**.
   These are planning estimates, not timings of the proposed forks.
4. At each screen publication, use **65,536 paired deals** against each policy's
   fresh D1, and fixed B, J, R06+B, plus frozen current and averaged training P2
   from the common starting checkpoint. Keep raw per-deal scores. A fresh-D1
   comparison has a different attacker for each P1; fixed-opponent comparisons
   isolate changes against the same opponent.
5. Confirm promising endpoints with **524,288 new paired deals**, and repeat
   the strongest training arm with an independent training seed. Report paired
   CIs, not just overlapping marginal score intervals. Multiple screened arms
   create selection bias: confirmation deals must be separate from screening.
6. Report whole-game gains and suffix-conditional gains. Conditional division
   by a shared reach probability is valid against a fixed opponent with the same
   P1 prefix. Do not use that simple decomposition between separately adapted
   fresh responders, whose early play and reach can differ.

Primary comparison: candidate versus the unchanged fork on fresh-D1 score.
M10+B remains the external baseline. Fixed-opponent wins diagnose what was
learned; they cannot substitute for the primary test. P2's standalone D1 score
is contextual: this phase trains an opponent for restricted M10 P1 play, not
a globally robust P2 policy.

## A. Frozen averaging: does publication hide useful learning?

**Hypothesis:** the replay-to-policy fit or historical averaging is losing
some of the useful behavior already present in the regret policy.

Freeze one checkpoint and its P1 replay. Refit P1 only, with identical starting
weights and optimizer state for each arm. Compare to current regret matching
and the online average from that **same** checkpoint. Keep evaluation P2 fixed.

| Arm | P1 O4 steps | Sampling / fit LR |
|---|---:|---|
| A0 control | 5,000 | Uniform replay draws, weighted loss; cosine 1e-3 to 1e-5 |
| A1 short | 1,000 | Same, with its complete cosine schedule |
| A2 longer | 15,000 | Same, with its complete cosine schedule |
| A3 proportional | 5,000 | Draw proportional to stored weight; unweighted loss |
| A4 lower fit LR | 5,000 | Original sampling; cosine 3e-4 to 1e-5 |

A3 targets the same full-replay weighted objective; **do not weight its loss
again**. The current minibatch weight normalization is a ratio estimator,
so finite-step gradients need not match. Check probabilities/weight handling
on a small frozen replay before scoring it.

Use a fixed held-out replay split for fit diagnostics, recording weighted
cross-entropy and action-probability error by public depth; correlated rows
mean this is not an independent game-performance test. Select on game scores,
not training loss alone.

Cached O4 measured about 3 ms/step for one player: approximately 3/15/45 seconds
of fitting at 1k/5k/15k, plus loading, sampling setup and scoring. Budget
**5-15 minutes** for the complete initial screen. A3's sampler cost must be
measured. No continuation tables or new traversals are required.

**Interpretation:** if longer fitting helps fresh D1, publication accuracy is
a lever. If current policy only wins against frozen training P2, that suggests
adaptation to that opponent, not a reason to discard averaging.

## B. Root allocation: move away from 90:1 without increasing total work

**Hypothesis:** the current allocation undersamples P2 updates and/or P1
average-strategy records relative to P1 regret traversals.

Use 8M total sampled claim edges/update, and compare the current 50:50 edge
allocation with target P1:P2 **root ratios 30:1 and 10:1**. Recompute counts
using smoothed measured per-root costs, preserving record/memory safeguards.
With illustrative costs of 2.3 edges/P1 root and 200/P2 root:

| Arm | Root ratio | P1 roots/update | P2 roots/update | Approximate P1 share of edges |
|---|---:|---:|---:|---:|
| B0 control | about 87:1 | 1.74M | 20k | 50% |
| B1 | 30:1 | 892k | 29.7k | 26% |
| B2 | 10:1 | 359k | 35.9k | 10% |

For ratio r and per-root costs e1/e2, choose K2 = 8M/(r*e1+e2), K1 = r*K2.
These numbers are projections, not actual requests to hard-code. A 1:1 ratio
would allocate almost all edge work to P2; reserve it as a stress test if the
first results point that way.

Track actual neural/tabular records, unique visited infosets, strategy replay
weight ESS, P1 reach, per-seat traversal seconds and policy movement. More
roots can still yield redundant records. Preserve the 1/K source-traverser
factor in averaging and the existing normalization of tabular updates.

**Follow-up B3 if B1/B2 trade away P1 learning:** keep P1's original work and
double P2's work, approximately **12M edges total**. This separates the benefit
of more P2 sampling from the cost of removing P1 samples. It is an additional
compute experiment, not an equal-work comparison.

## C. Recent averaging: is a long history slowing the suffix?

**Hypothesis:** the accumulated average retains poor early strategies after
the current suffix has adapted. Test after A so fitting error is separated
from which strategies we average.

During a 500-update continuation, collect a separately tagged strategy stream
and publish averages of the **last 125 and 250 updates**, alongside the normal
full-history average. Fit all three with the same selected O4 settings. Keep
the existing own-reach/sampling corrections and specify the time weights
within each window; use the usual linear iteration weights initially.

Store source iteration explicitly. It cannot be reconstructed from the current
combined weight alone. Do not average network parameters or simply average
behavior probabilities across policies: correct strategy averaging must account
for each policy's own reach. The separately collected traversal records provide
that weighting.

This changes the deployed averaging horizon, and does not inherit a blanket
CFR convergence claim. Require fresh-D1 confirmation. Replay collection and
extra fits add cost; keep bounded buffers and measure the overhead. First
results require roughly **25-40 minutes**, rather than a frozen-fit-only test.

## D. Regret fitting: larger batches and a targeted LR test

**Hypothesis:** noisy minibatches or optimizer steps prevent useful regret
targets from producing a better policy. Change one factor per initial arm.

| Arm | Steps/update/player | Batch | Regret LR |
|---|---:|---:|---|
| D0 control | 120 | 4,096 | Fixed 3e-4 |
| D1 larger batch | 120 | 16,384 | Fixed 3e-4 |
| D2 lower LR | 120 | 4,096 | Fixed 1e-4 |
| D3 more fitting, conditional follow-up | 240 | 4,096 | Fixed 3e-4 |

D1 has the best historical support, though only a small late-D8M gain.
D2 is a hypothesis for this new game, not a repeat of the 30-claim rescue:
our current LR has not decayed to near zero. D3 is worth trying only if the
fit audit indicates more optimization actually helps; previous 480-step runs
did not justify their cost.

Evaluate the same held-out cumulative-target batch before/after fitting, with
targets fixed for that comparison. Log scale, fit residual, policy change and
actual game scores. A low residual alone can mean fitting sampled noise.
The control spends about 0.54 s/update fitting regrets, so even doubling this
part is much smaller than doubling total runtime; larger-batch throughput
must be measured rather than assumed linear.

## E. Traversal scale: more data per update

**Hypothesis:** the remaining limiter is coverage/variance, as in the D8M lineage.
Compare **8M versus 16M sampled edges/update**, holding seat allocation and fit
settings fixed. Use batching/microbatches to retain GPU utilization and memory
safety; do not increase action expansion at the same time.

At 1.6-1.7 s traversal plus roughly 0.7 s fitting, doubling traversal projects
to **about 4.0 s/update**, before publication/checkpoint overhead. A 250-update
screen should take roughly **20-25 minutes**. Also compare 250 large updates
with 500 control updates for approximately matched sampled work. Keep both
per-update and wall-time views: more samples can help an update but lose at
equal time. An 8M replay cap may limit retained strategy coverage; log retention
and ESS before deciding to increase replay size.

## Order, stopping and combinations

1. Run A first: cheap, and it separates fitting from traversal/learning.
2. Run unchanged control, B1/B2 and D1 from a common checkpoint. These are the
   highest-priority training forks, roughly **one hour** for the initial screen
   if their costs stay near the control; allow more for larger batches.
3. Try D2 and E, then C if current-policy gains continue to exceed average gains.
4. Extend promising arms to 1,000 updates. Combine only independently promising
   changes, then compare that combination with the unchanged control.

Pause a fork for numerical/correctness errors. Otherwise finish its short
budget before judging a noisy curve. A reproducible **0.05-0.10 pp** fresh-D1
gain would be worthwhile here: at 8.5% suffix reach, 0.10 pp whole-game gain
corresponds to about 1.18 pp conditional gain against a common opponent.
These are useful effect sizes, not a promise that 65k deals can resolve them.
If confirmation CIs remain wide, report uncertainty instead of declaring a win.

If none improves the main measure, the conclusion is that these quick recipe
changes did not rescue this restricted-prefix experiment. It would not establish
that B is optimal, that neural suffix learning cannot work, or that an alternating
early/suffix retraining loop is exhausted.

## Required result record

For each arm, append hypothesis, exact settings, source checkpoint/hash, source
code version, seeds, update range, actual root/edge counts, timing breakdown,
replay/fit diagnostics, and the final policy artifact path. Include failures and
neutral results. Preserve raw scores and distinguish measured from projected
timings.

| Arm | Status | Wall time | P1 fresh-D1 win [95% CI] | Paired change vs control [95% CI], pp | Frozen-P2 change | Interpretation |
|---|---|---|---|---|---|---|
| Frozen A0-A4 | Complete | About 250 s including load, controls and scoring | See below | All variant CIs include zero | Saved in raw results | Keep standard O4 for training screen |
| Control, B1/B2, D1/D2, E | Control running; others queued, 250 updates each | Not measured | Not measured | Not measured | Not measured | Awaiting execution |
| C, B3, D3, longer confirmations | Conditional follow-ups | Not measured | Not measured | Not measured | Not measured | Require review of the screen |

The run reports now contain outcome summaries for
[M](2026-10-23_06-16-00_69_claim_nested_m09_continuation.md),
[Q](2026-10-23_11-56-00_69_claim_p2_three_claim_meta_loop.md),
[R](2026-10-24_16-57-57_69_claim_r_two_decision_meta_loop.md),
[both-fixed suffix training](2026-10-25_15-52-00_69_claim_m10_r06_neural_suffix_cfr.md),
[fixed-P1 neural training](2026-10-25_19-21-47_69_claim_fixed_m10_unrestricted_p2_neural_cfr.md),
and the [current hybrid](2026-10-26_00-37-15_69_claim_hybrid_tabular_p2_neural_suffix.md).
Historical launch/progress sections remain dated; completed outcome summaries
take precedence over their old forward-looking status text.

## Execution record: 26 October

### Preserved starting point and bounded queue

The original run stopped cleanly at **3,154**, with networks, replay,
optimizers, tabular state and RNG saved. The screen holds an immutable hard
link to that checkpoint; future atomic replacements of the original checkpoint
will not change the screen's source.

- VM run: `/root/liars_poker/artifacts/cfr69_hybrid_screen_20261026/`.
- Source: `source_checkpoint.pt.zst`, SHA256
  `0b94c1f93ccca67e65da8198163aa23cf66a4a2277becbc62dd817a7674dea56`.
- Runner: `scripts/run_cfr69_hybrid_screen.py`, tmux `cfr69_hybrid_screen`.
- Dashboard: `scripts/monitor_cfr69_hybrid_screen.py`, port **18798**;
  local tunnel `scripts/tunnel_cfr69_hybrid_screen_dashboard.ps1`.
- Logs: `status.json`, `events.jsonl`, per-stage logs, and `review.json` at each
  completed stage or error. `PAUSE` in the screen directory prevents the next
  stage; an individual arm's `PAUSE` requests a stop at its next safe boundary.

Queue order: frozen A0-A4 plus same-checkpoint online/current controls, then
**unchanged control, roots30, roots10, regret16k, regret_lr1e4, edges16m**.
Every training arm starts from 3,154 and ends at **3,404**, with publications
at **3,279 and 3,404**. The 16M arm initially has the same 250-update count;
its matched-work 500-update control remains a follow-up.

Each training publication uses 65,536 games per existing evaluator cell,
retaining per-game arrays. Final paired comparisons use identical sampling
metadata and the unchanged control. The queue also evaluates final P1 policies
against the same frozen source-checkpoint P2 policies. It then stops for review;
it does not automatically promote a noisy winner to an indefinite run.

Expected full-screen time is **roughly 1.5-2 hours**, subject to actual batch
costs. This is an estimate; the dashboard records measured stage durations.

### Implementation details and deviations from the proposed protocol

- The A fits exclude the same **8,192 held-out replay rows** from all fitting
  arms. This is a controlled comparison on almost all of the original replay,
  not a bitwise reproduction of production O4. Report held-out weighted
  cross-entropy and total variation alongside actual game scores.
- Frozen opponent controls use **online averaged neural P2 plus averaged
  tables**, and **current regret-matching neural P2 plus current tables**, all
  from checkpoint 3,154. The former is explicitly the online average, not a
  separately O4-refitted P2. All P1 candidates see the same opponents.
- Proportional sampling uses a precomputed GPU cumulative-weight array and
  batched search, avoiding a full 8M-row categorical setup per fit step.
  The loss is unweighted after proportional sampling.
- Current regret policies are exposed through logits whose masked softmax
  equals regret matching, including zero-regret fallback. This matters because
  D1's batched prefetcher consumes model logits; overriding only the ordinary
  play method would give it the wrong policy probabilities.
- Short training forks retain playable policies and logs, **not one full
  replay checkpoint per arm**. There was about 9.7 GiB free before setup; each
  ordinary policy snapshot is about 81 MiB, while a full checkpoint is 1.4 GiB.
  An interrupted short fork restarts from the preserved common source. A
  selected arm can be reproduced and extended from that source. No historical
  files were deleted. The original full checkpoint remains preserved.
- Training knobs are opt-in arguments on `run_cfr69_neural_suffix.py`; the
  original run's default settings remain the same. Full-memory batch ceilings
  remain **131,072 P1 / 4,096 P2**, with the existing memory controller.

### Checks completed before launch

1. Python compilation and shell launch syntax checks passed.
2. Root-budget arithmetic checks passed for 30:1, 10:1 and a binding replay
   capacity limit. Runtime growth/memory bounds can temporarily override the
   requested ratio and are logged.
3. Frozen uniform and proportional fitting completed with real 256-game
   fresh-D1 and fixed-opponent smoke evaluations. The current-policy softmax
   interface matched direct regret matching on the checked legal states.
4. A two-update full-size traversal smoke combined 30:1 roots and regret batch
   16,384. It produced **8,026,916 / 7,980,726 edges**, using
   **909,808 / 30,327** and **906,759 / 30,225** roots, respectively.
   Updates took **3.24 / 2.87 seconds**, followed by successful O4 publication
   and evaluation. This combined smoke is a correctness/performance check,
   not one of the one-factor scientific comparisons.
5. Smoke testing caught and fixed an engine-spec attribute assumption and a
   PyTorch overlapping-view CDF normalization error before full launch.
6. The detached runner, averaging child and dashboard were verified live;
   the first full A0 result appeared on the dashboard.

### Scheduled reviews

`scripts/watch_cfr69_hybrid_screen.py` schedules local follow-ups through the
normal [Codex non-interactive resume interface](https://learn.chatgpt.com/docs/non-interactive-mode).
It uses this same conversation, normal approval/sandbox handling, no database
edits, and no credential copying. First review is scheduled 20 minutes after
watcher launch, then about 20 minutes after each completed review, at most six
reviews within four hours. Calls are serialized. Failed invocations are logged
and retried at a slower cadence; they do not start parallel review agents.

The watcher was verified running with a scheduled first check. **Successful
delivery of that future review has not yet been observed.** Reviews require the
laptop awake and Codex available; the VM experiment queue does not. Watcher logs,
review outputs and failures are in local `artifacts/cfr69_hybrid_screen_reviews/`.
Creating `STOP_REVIEW` there cancels future checks. The review prompt asks for
measured results, fixes for actual failures, and justified continuation decisions
while respecting any newer user instructions.

## First result: frozen averaging screen

**Subsequent pause, 26 October:** At the user's request, the queue paused after
the `roots10` arm finished update 3,404 and its final evaluation. The control,
roots30 and roots10 arms are preserved; the remaining arms have not started.
Local scheduled review follow-ups were stopped. The 5090 is now running the
[bounded V continuation-adjustment comparison](2026-10-26_04-39-34_69_claim_v_brown_fixed_menu_screen.md).
No automatic hybrid restart is configured for the end of that comparison.

Completed before the training forks, using checkpoint 3,154 and **65,536 paired
deals per matchup**, seed **2026102608**, batch 4,096. All scores below are
**P1 wins against its own fresh D1**. The different evaluation seed means these
absolute scores should not be read as a time-series decline from the original
dashboard; use the within-screen paired comparisons.

| Averaging arm | Fit time | P1 win | Paired difference vs A0, pp [95% CI] |
|---|---:|---:|---:|
| A0: standard 5k O4 | 15.16 s | 48.90975% | Reference |
| A1: 1k steps | 3.00 s | 48.88860% | -0.02114 [-0.06241, +0.02012] |
| A2: 15k steps | 43.34 s | 48.92499% | +0.01525 [-0.03161, +0.06210] |
| A3: weight-proportional draws | 12.73 s | 48.92670% | +0.01696 [-0.02493, +0.05884] |
| A4: lower peak fit LR | 14.93 s | 48.91548% | +0.00574 [-0.02721, +0.03868] |

Same-checkpoint online averaging scored **48.86594%**, and current regret
matching **48.91475%** on this same fresh-D1 panel. These controls do not show
the large robustness advantage one would hope for if publication were hiding
a dramatically stronger current policy.

**Decision:** retain standard 5k O4 for the training forks. Neither longer
fitting nor proportional sampling gives a clear fresh-D1 improvement on this
screen. Their small positive estimates remain candidates for later confirmation,
not established wins. This result does not test recent-window averaging or
changes to which strategies training generates.

Full marginal CIs, paired changes against M10+B, held-out fit diagnostics,
fixed-opponent scores and per-game arrays are under VM
`artifacts/cfr69_hybrid_screen_20261026/average/`. A local captured dashboard
record is `artifacts/cfr69_hybrid_screen_launch_state.json`. The queue advanced
to the unchanged training control automatically after these evaluations.
