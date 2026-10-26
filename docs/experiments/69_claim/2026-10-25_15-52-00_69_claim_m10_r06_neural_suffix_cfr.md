# Neural CFR+ suffix training behind M10 and R06

> **26 October outcome review:** See [the results and interpretation below](#outcome-review-recorded-26-october-2026). Earlier launch/progress statements describe their dated stages.

## Purpose and policy definition

Train both players' later decisions while keeping their first two decisions fixed:

| Public history before acting | Acting player | Policy |
|---|---|---|
| Empty | P1 | M10 opening |
| `(c)` | P2 | R06 first reply |
| `(c,r)` | P1 | M10 second decision |
| `(c,r,a)` | P2 | R06 second decision |
| Four or more claims | Either | New neural CFR+ suffix |

M10 is the final 6,000-update snapshot. R06 is the final 2,000-update snapshot.
The [matched Q/R comparison](2026-10-25_15-45-00_69_claim_qr_common_attack_and_p2_selection.md)
explains the P2 choice and includes results, uncertainty, and second-decision ablations.

This is CFR+ in a **restricted game**: the early decisions are immutable. It can improve later play
under those openings, but has no guarantee of reducing unrestricted whole-game exploitability.
An attacker can choose a different early strategy and reach suffix distributions that are rare in training.
Whole-game evaluation therefore remains necessary. We are not using a root gadget or an LP here.

## How training works

Every traversal samples a legal deal without replacement, then samples M10/R06's early actions.
The fixed actions are chance transitions in this restricted game. If a CALL ends the game before the suffix,
there are no neural regret or average-strategy records for that traversal. Otherwise GPU CFR+ continues
through the entire remaining game to terminal outcomes.

This samples the joint hand distribution induced by the actual frozen prefixes, including blockers and
the information in each action. We do not start suffix roots from uniform independent hands, and do not
apply a second opponent-reach multiplier to regret targets.

There is **no fixed continuation-value table, responder menu, or terminal value-network approximation**.
Both suffixes learn together. The small Q network is the original recipe's sampled-traversal control variate;
it reduces variance and does not replace terminal outcomes with learned leaves.

## Initialization and relationship to D8M/B

All regret replay and strategy reservoirs start empty. Cumulative regrets start at zero; B's old cumulative
regrets, optimizers and replay data are not imported. The first simultaneous CFR update uses B's behavioral
suffix policy to collect fresh advantages. Subsequent updates use the new regret networks. The average-policy
networks start from B's weights with fresh optimizers, and fit only the newly collected suffix reservoir.

This avoids calling a mature inherited D8M checkpoint a fresh run. B itself came from a long sequence of
smaller-to-larger updates, documented in [the neural recipe](../../explainers/69_claim_neural_cfr_plus_recipe_and_lessons.md).
The present experiment borrows the successful late recipe, with an explicit short ramp and changed prefixes.

| Setting | This experiment |
|---|---|
| Regret networks | Two hidden layers of 2,048 per player |
| Average-strategy networks | Two hidden layers of 1,024 per player |
| Regret update | Cumulative, aggregate before clipping, unit regression weights |
| Regret learning rate | Fixed `3e-4` |
| Regret fit | 120 steps/player/update, batch 4,096 |
| Online average fit | 30 steps/player/update, batch 1,024 |
| Replay capacity | 8 million regret rows/player; 8 million strategy reservoir rows/player |
| Regret replay lifetime | Current update only; persistent regret information is in the networks |
| Strategy averaging | Linear iteration weights; persistent reservoir |
| Traverser expansion | All legal raises on its first **learned** decision; 8 thereafter |
| Sparse inclusion | One highest-regret raise plus random raises, with inclusion correction |
| Opponent actions | Sampled according to its current policy |
| CALL | Exact terminal payoff for the sampled deal |
| Q | Fresh width-256 baseline; 200 fit steps, approximately every 100 million sampled suffix edges |
| GPU arithmetic | FP32 networks with PyTorch `high` matmul precision; no half-precision policy conversion |
| O4 evaluation policy | Frozen-reservoir refit: 5,000 steps/player, batch 16,384, cosine LR `1e-3` to `1e-5` |
| Publication | Updates 25, 50, 75, 100; then every 125 updates |
| Regular evaluation | 16,384 paired-seed games per seat/opponent; 95% sampling confidence intervals |
| Checkpoint | Atomic compressed full training checkpoint every 15 wall minutes and after publication |

The O4 fit operates on a frozen reservoir in the same process. It copies the strategy networks and optimizer
state, fits the copy, and publishes it without changing the online training networks. This avoids writing
and loading a redundant multi-GB `FIT_INPUT.pt` file. No existing artifacts were deleted for this run.

## Update ramp and GPU optimization

The intended **combined sampled suffix-edge** budget is:

| Updates | Intended edges/update |
|---|---:|
| 1–10 | 1 million |
| 11–25 | 2 million |
| 26–50 | 4 million |
| 51 onward | 8 million |

Each seat receives half the intended edge budget. Root counts adapt to observed edges/root, rather than
copying the old full-game 1:4 root ratio. Counts are bounded by replay capacity and can at most double from
one update to the next. Actual edges fluctuate; the dashboard reports actual work, not only the target.

Batch sweeps covered 256 through 131,072 roots. A second sweep used learned regret networks and the full
8-million-row replay allocations, since B's short initial suffix badly understates later frontier size.

| Full-capacity learned-policy sweep | P1 edges/s | P2 edges/s | P1 peak allocated | P2 peak allocated |
|---|---:|---:|---:|---:|
| 16,384 roots/batch | 5.97M | 3.31M | 17.22 GiB | 11.73 GiB |
| 32,768 | 6.16M | 4.50M | 23.92 GiB | 13.05 GiB |
| 65,536 | Out of memory | 5.21M | — | 15.81 GiB |
| 131,072 | Out of memory | 5.47M | — | 21.16 GiB |

These are two-traversal measurements with record commits disabled, not total training throughput.
Production includes record aggregation, regression, reservoir writes, Q fits, checkpoints and evaluation.
After restoring the larger batches, production updates 20–25 took 4.73–6.38 seconds each for
1.92–2.01 million actual suffix edges. The first full O4 publication and its evaluations completed,
and the runner advanced automatically to update 26.
At updates 40–43, the adaptive controller was using batches 24,576 / 98,304 and completing
3.74–4.13 million suffix edges in 4.97–5.46 seconds/update. The ramp therefore continued successfully
beyond the first publication; the larger measured batches were not left disabled after recovery.
Initial production batches are 16,384 P1 / 65,536 P2, with an adaptive controller and measured upper bounds
32,768 / 131,072. The controller can reduce or increase batches as the policy changes.

### Startup finding

The initial edge controller extrapolated from B's very short suffix and attempted to increase roots by more
than two orders of magnitude on update 2. Fresh regret matching explores a larger tree, making this estimate
unsafe for the complete update's memory use. Checkpoint rollback recovered correctly. The controller now
limits root growth to 2x/update. Updates 2–17 then completed. The overly small emergency batches were
subsequently reset to the measured production sizes after a clean update-17 checkpoint.

## Evaluation and interpretation

For each published average policy, evaluate:

- P1 against pure B, pure J, R06+B suffix, and its own fresh receding D1 P2 attacker.
- P2 against pure B, pure J, M10+B suffix, and its own fresh receding D1 P1 attacker.

The attacker sees the complete composite strategy, including both tabular decisions, when computing its
hand posterior and candidate values. It does not accidentally use B's early probabilities. It remains the
existing **CALL-leaf depth-one** attacker, not an exact BR and not optimized-early-plus-D1. In particular,
P2's fresh-D1 score should not be treated as the main exploitability certificate; the Q/R work showed why.
Generating new optimized early attacks against a changing suffix requires further continuation work and
is deliberately not hidden inside this inexpensive monitoring loop.

All numbers are reported from the evaluated player's perspective. The baseline uses the same M10/R06
prefixes followed by B, measured with the same evaluator and seed. Both seats' `prefix_B` baselines sum
to 100%, providing an additional payoff-orientation check. Sampling CIs do not cover policy approximation
or attacker search error. Early results have not yet established an improvement.

Baseline (16,384 games, before suffix training):

| Evaluated seat | vs B | vs J | vs other frozen prefix + B | vs own fresh D1 |
|---|---|---|---|---|
| P1: M10+B | 50.393% [49.810, 50.976] | 53.120% [52.562, 53.677] | 50.601% [50.043, 51.159] | 49.249% [48.562, 49.937] |
| P2: R06+B | 49.816% [49.273, 50.359] | 52.169% [51.626, 52.713] | 49.399% [48.841, 49.957] | 48.764% [48.128, 49.401] |

## Validation

- For every prefix depth, 2,048 random public-history/hand rows matched the existing playable M/R implementation.
- All tested probability rows normalized; legal packed R actions mapped to the correct global action columns.
- Rank-count-to-hand lookup matched the evaluator's hand order.
- Explicit products of early action probabilities matched the fresh responder's reach vectors for both seats.
- Traversal profiles and replay rows contained no learning records before depth four.
- The smoke run completed two updates, O4 refitting and all whole-game evaluation modes.
- Its compressed checkpoint resumed successfully and completed update three with the same frozen-prefix hashes.
- Production completed the fixed-prefix+B baseline and update-17 checkpoint; ongoing results are on the dashboard.
- The first full 5,000-step/player O4 publication at update 25 completed and automatic training resumed afterward.
- The actual dashboard JavaScript was exercised against its declared DOM IDs and live API data: numerical
  results, confidence-interval graphics and both seat graphs rendered without runtime errors.

The smoke tests found and fixed an omitted runtime Q setting, a gradient retained through the B initialization,
a duplicate logging field, and missing Q settings after checkpoint restore before leaving the production run.

## First publication: update 25

This is an initial fresh-buffer result, **not an improvement claim**. The average suffix is still young:
P1's fresh-D1 score is worse than the B-suffix baseline. Training continues under the stated schedule.

| Evaluated seat | vs B | vs J | vs other frozen prefix + B | vs own fresh D1 |
|---|---|---|---|---|
| P1, update 25 | 49.552% [48.970, 50.134] | 52.068% [51.511, 52.624] | 50.014% [49.457, 50.571] | 47.457% [46.785, 48.130] |
| P2, update 25 | 49.052% [48.508, 49.596] | 51.473% [50.930, 52.017] | 49.232% [48.674, 49.790] | 48.719% [48.085, 49.354] |

For reference, the baseline fresh-D1 scores were 49.249% for P1 and 48.764% for P2.
The different time scales matter: B's inherited training lineage had tens of thousands of updates.
We should judge a sustained trajectory rather than select a conclusion from this first publication.

## Files and operation

### Progress review: evaluated through update 725

Reviewed when training was at update 827: 6.228 billion sampled suffix edges and 95.2 minutes of measured
training work, excluding publication/checkpoint overhead. Training was running normally; both strategy reservoirs
were full at 8 million rows. Recent updates took about 6.8 seconds. No training settings were changed for this review.

![Suffix progress relative to the original B suffix](cfr69_neural_suffix_progress_725.png)

| Whole-game measurement | Original B suffix | Update 725 | Change, percentage points |
|---|---:|---:|---:|
| P1 vs own fresh D1 | 49.249% | 48.874% | -0.375 |
| P2 vs own fresh D1 | 48.764% | 48.774% | +0.009 |
| P1 vs R06+B | 50.601% | 50.843% | +0.242 |
| P2 vs M10+B | 49.399% | 49.411% | +0.012 |
| P1 vs pure B | 50.393% | 50.427% | +0.034 |
| P2 vs pure B | 49.816% | 49.642% | -0.174 |
| P1 vs pure J | 53.120% | 53.145% | +0.025 |
| P2 vs pure J | 52.169% | 52.067% | -0.102 |

The run has largely recovered its early regression; it has **not demonstrated the intended robustness improvement**.
P1 fresh-D1 was 47.457% at update 25, recovered to 48.903% at 350, then stayed near 48.87–48.88% through 725.
At 725 its 95% CI is [48.188%, 49.561%]; P2's is [48.137%, 49.410%]. The separately reported CIs do not establish
the significance of the small changes. Evaluation seeds are matched, but per-game arrays were not retained for
paired-difference confidence intervals. Checkpoints are correlated measurements, not independent replications.

**Most important interpretation:** training fixes M10 and R06's early decisions, whereas the whole-game D1
attacker is free to choose different early actions. The suffix is trained under the former hand distributions.
The small P1 gain versus R06+B together with the lack of a fresh-D1 gain is consistent with this mismatch, but
does not by itself prove it is the cause. A clean next diagnostic is to constrain the attacker's early decisions
to the training prefix and use fresh D1 only in its suffix, comparing B and the learned suffix on paired deals.
That separates restricted-game improvement from failure under different early ranges.

**Fit diagnostic:** over updates 601–827, the median ratio of post-fit absolute target error to pre-fit error was
1.048 for P1 and 1.120 for P2; the absolute error increased on about 97% and 100% of updates respectively.
These are training-set, visit-weighted absolute errors against the aggregated noisy targets. The optimizer minimizes
squared error, so this is not proof its actual objective worsened, and it is not a held-out test. The historical D8M
final update also had ratios above one (about 1.064 / 1.101). This is a reason to inspect regret update fidelity,
not evidence of a newly confirmed implementation error or a justification for blindly increasing fit steps.

The Q baseline was active and its latest validation MSE was about 0.0115 (RMSE 0.107), versus about 0.965 for
the zero predictor. This is the internal variance-reduction target, **not** evidence of a uniformly accurate
continuation-value model. There is no obvious Q fit collapse in these logs.

At update 827 there were about 106k / 102k distinct visited regret infosets for P1/P2 and 266k / 377k regret rows.
Billions of traversed edges therefore should not be confused with billions of distinct states. Sparse coverage of
attacker-induced histories remains possible. Merely extending the same run is not yet an evidenced solution.

Analysis code: `scripts/analyze_cfr69_suffix_progress.py`. Frozen input and computed statistics:
`artifacts/cfr69_suffix_dashboard_analysis.json` and `artifacts/cfr69_suffix_progress_analysis.json`.

Update 850 completed during this review and did not change the interpretation: P1 fresh-D1 48.918%
[48.231, 49.605], P2 fresh-D1 48.773% [48.138, 49.409], P1 vs R06+B 50.855%, P2 vs M10+B 49.405%.
Training continues unchanged after this read-only review.

### Paired fixed-opening D1 diagnostic: update 1100

This diagnostic compares the original B suffix with published update 1100,
keeping the evaluated player's M10 (P1) or R06 (P2) first two decisions fixed.
For the **fixed-opening attacker**, the opponent also follows its M10/R06
first two decisions, then switches to a fresh receding D1 response to the
evaluated composite policy. For the **unrestricted attacker**, fresh D1 acts
from its first decision. These are separate responders to B and update 1100,
not a responder frozen against B and reused for both.

Each of the eight cases uses the same 65,536 sampled joint deals and raise
uniforms. Joint deals use the game's deal probabilities, including card
removal. CALL branches are integrated analytically, and raises are sampled
conditional on continuing. Win-rate and paired-difference CIs therefore use
empirical payoff variance, rather than a Bernoulli approximation. All reported
scores are from the evaluated player's own seat. The unrestricted control
uses the same seed and sample as the restricted test.

The evaluator asserts identical per-deal four-claim reach and pre-suffix payoff
between B and update 1100 in the restricted test. It also checks that the
two seats' early payoff contributions plus surviving mass sum to one, and
that the restricted attacker first uses D1 at public depth 4 (P1 attacker)
or 5 (P2 attacker). The 256-deal smoke test passed these assertions before
the full run. No neural training settings or policies were changed.

![Paired suffix diagnostic with fixed and unrestricted attacker openings](cfr69_suffix_prefix_diagnostic_1100.png)

| Evaluated seat / attacker | B suffix win rate | Update 1100 win rate | Paired change, percentage points (95% CI) |
|---|---:|---:|---:|
| P1 / frozen M10-R06 openings, then D1 | 50.6704% | 50.9331% | **+0.2626 [+0.2237, +0.3016]** |
| P1 / unrestricted D1 | 48.8157% | 48.3019% | **-0.5138 [-0.6813, -0.3463]** |
| P2 / frozen M10-R06 openings, then D1 | 48.9002% | 48.9424% | +0.0422 [+0.0002, +0.0842] |
| P2 / unrestricted D1 | 48.4888% | 48.4483% | -0.0405 [-0.0877, +0.0067] |

**Interpretation:** P1 has learned a measurable improvement against late D1
under the training openings, while regressing against unrestricted D1.
The difference between those improvements is +0.7764 pp
[+0.6075, +0.9453]. This supports the opening/range mismatch explanation;
it does not prove that mismatch is the only cause or establish exact
exploitability. The fresh attacker can also change its actions in response
to the new suffix. P2's fixed-opening gain is small and only marginally
positive on this sample; its unrestricted change is inconclusive. These are
individual 95% intervals, with no multiple-comparison correction.

Under the common frozen openings, 12.3869% of probability mass reaches the
third P1 decision. The P1 point-estimate gain is therefore about 2.12 pp
conditional on reaching that suffix; the P2 point estimate is about 0.34 pp
conditional on the same event (before P1's third decision). These conditional
figures are ratios of estimates, not separately confidence-bounded results.
The unrestricted P1 attack reaches the suffix 8.8191% of the time against B
and 9.9943% against update 1100; for the P2 test the figures are 9.2013%
and 9.2005%. Thus the unrestricted comparison changes the distribution of
reached histories as well as the suffix policy.

The next useful training change is to expose the suffix to opponent openings
and resulting hand ranges beyond the single frozen M10/R06 pairing, including
attacker-induced histories, while keeping the evaluated player's deployment
prefix fixed. This diagnostic does not justify replacing B globally or claim
that more updates of the unchanged restricted game will solve the issue.
It also makes a complete failure to learn a less plausible explanation for
P1, although regret/average fitting quality can still limit improvement.

The full eight-case diagnostic took **232.6 seconds**. Individual cases took
16.1-44.0 seconds. All full-run assertions passed. Training resumed from the
update-1225 checkpoint with the original settings and was verified advancing
at update 1226. Its dashboard remains at **http://localhost:18795**.

Code: `scripts/diagnose_cfr69_suffix_fixed_prefix.py`, using the existing
batched evaluator with optional prefix restriction and auditing. Results,
per-deal payoff/reach arrays and the exact sampled inputs are retained in
`artifacts/cfr69_suffix_prefix_diagnostic_20261025/` (`metrics.json`,
`samples.npz`, `inputs.npz`). The main training run checkpointed at update
1225 for this diagnostic; its launcher resumed automatically afterward.
Both the smoke and full results are copied to the laptop. Archive SHA256:
`5ffd68c494e3d6daf14f30b7d495323379b10c61fb5e0562a42bf0cac9834556`.
Figure generator: `scripts/plot_cfr69_suffix_prefix_diagnostic.py`.

### Run files

**Superseded on 25 October:** at the user's request this run was checkpointed
and paused at update **1267**, with a persistent `PAUSE` file. The following
[fixed-M10 P1 / unrestricted neural P2 experiment](2026-10-25_19-21-47_69_claim_fixed_m10_unrestricted_p2_neural_cfr.md)
starts fresh. This run's artifacts are preserved; its dashboard remains available.

- Dashboard: **http://localhost:18795**.
- Reconnect from laptop: `powershell -File scripts/tunnel_cfr69_neural_suffix_dashboard.ps1`.
- VM run: `/root/liars_poker/artifacts/cfr69_neural_suffix_20261025/`.
- Launcher: `scripts/start_cfr69_neural_suffix.sh`; tmux session `cfr69_neural_suffix`.
- Dashboard tmux session: `cfr69_neural_suffix_dashboard`.
- Trainer: `scripts/run_cfr69_neural_suffix.py`.
- GPU prefix lookup: `liars_poker/training/frozen_prefix.py`.
- Playable composition: `scripts/cfr69_neural_suffix_policy.py`.
- Evaluation: `scripts/evaluate_cfr69_neural_suffix.py`.
- Correctness checks: `scripts/check_cfr69_neural_suffix.py`.
- Learned-policy/full-capacity sweep: `scripts/benchmark_cfr69_suffix_trained.py`.
- Test artifacts: `artifacts/cfr69_neural_suffix_checks_20261025/`, `artifacts/cfr69_neural_suffix_smoke_20261025/`.

`manifest.json` records the exact prefix paths and SHA256 hashes. A playable publication requires its neural
`snapshots/<update>i/average_policy/` **and** these frozen prefix tables, linked by `composite.json`:

- `artifacts/cfr69_nested_meta_20261021/solve_m10/snapshot_06000/{opening,response}.npy`.
- `artifacts/cfr69_r_meta_20261024/solve_r06/snapshot_02000/{p2_first,p2_second_packed}.npy`.

The exact new training source bundle is `artifacts/cfr69_neural_suffix_source_20261025.tgz`, SHA256
`a9262819b6db7d528c22949967d2b5f0132417d850e285b83ed4b81eb9836194`, also recorded in the run manifest.
The initial results, checks and update-25 playable neural suffix have been copied to the same artifact paths
on the laptop. Transfer archive: `artifacts/cfr69_neural_suffix_start_results.tgz`, verified SHA256
`086ed93bde1a671c070165ac5199f5d08344d60c9e285e84ba36ffcb0920e545`.

`training.jsonl` contains per-update work, losses and timing. `evaluations.jsonl` contains the dashboard scores;
each evaluation also has its own metrics and progress file. `latest_checkpoint.pt.zst` contains networks,
optimizers, strategy reservoirs, Q replay, RNG and controller state. Recent regret replay is intentionally
not persisted because it is cleared before the next update.

The run continues without a fixed time limit. A `PAUSE` file or SIGINT requests a checkpointed stop after the
current update/publication. GPU OOM restores the last complete checkpoint with smaller batches, rather than
saving a partially applied update. Other errors stop and are shown on the dashboard. Disk-space guards
prevent overwriting the previous checkpoint without room for an atomic replacement. The old R run stays paused.

## Outcome review recorded 26 October 2026

Saved scores were re-read for this review; no new games were run. The [archived numerical evidence](../../figures/cfr69_documentation_outcomes_20261026.json) includes source metric paths and the neural publication records. Intervals below cover evaluation sampling, not training variability, continuation-table error or missed stronger attacks.

Paused at update **1,267**; final published average **1,225**. These final routine evaluations use 16,384 games per cell, so the earlier paired 1,100 diagnostic remains the more informative test of the failure mechanism.

Scores are from the **seat named in the metric**, higher is better. Changes are percentage points.

| Metric | Seat win rate [95% CI] | Paired change from same-run baseline [95% CI], pp |
|---|---|---|
| P1_B | 50.4522% [49.8654, 51.0391] | Not recorded in this routine evaluation |
| P1_J | 53.1908% [52.6298, 53.7517] | Not recorded in this routine evaluation |
| P1_fresh_D1 | 48.9128% [48.2256, 49.6000] | Not recorded in this routine evaluation |
| P1_prefix_B | 50.8724% [50.3112, 51.4337] | Not recorded in this routine evaluation |
| P2_B | 49.6637% [49.1205, 50.2070] | Not recorded in this routine evaluation |
| P2_J | 52.0887% [51.5455, 52.6319] | Not recorded in this routine evaluation |
| P2_fresh_D1 | 48.7638% [48.1279, 49.3997] | Not recorded in this routine evaluation |
| P2_prefix_B | 49.4099% [48.8517, 49.9681] | Not recorded in this routine evaluation |

### Interpretation and next decision

The paired diagnostic above found improvement under the fixed opponent openings, but deterioration against unrestricted fresh D1. That supports the range/coverage hypothesis: learning only under two frozen prefixes did not produce a robust improvement against attacks that change early play. It motivated allowing P2 to adapt, rather than proving that suffix learning itself is useless.

[Concrete follow-up experiment plan](2026-10-26_03-23-38_69_claim_hybrid_improvement_screen.md). The [frozen cross-play and recipe audit](2026-10-26_03-03-13_69_claim_hybrid_crossplay_and_recipe_audit.md) separates learned suffix improvement from fresh-responder performance.
