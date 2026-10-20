# 69 claims: regret-record weights, then regret LR × fit steps, then additive Q expansion

**Status: proposed (15 October 2026), for Codex.** It follows the two running screens:
- the [18-arm allocation screen](2026-10-14_07-19-33_69_claim_small_budget_expansion_lr_screen.md);
- the [ten-arm fitting screen](2026-10-14_16-18-15_69_claim_expansion_fitting_and_lr_screen.md).

Background and figures are in [section 8 of the work-unit explainer](../../explainers/training_work_units_roots_edges_updates_and_fitting.md).

## Why: almost all regret data is being discarded by its weights

Each regret record is stored with weight 1 / (probability that the traverser's own claim sampling reached it). That is the product of the inclusion probabilities along its path. The regret fit multiplies each row's loss by this weight, normalised per batch (`_train_model`). Each player's regret buffer holds only the current iteration's records.

Median effective sample size (ESS) of those weights over each arm's latest 200 iterations, read from the trainers' logs:

| Schedule | ESS fraction | Effective rows per iteration | Max weight |
| --- | ---: | ---: | ---: |
| full/2/2, full/4/2, full/8/2 | 0.1–0.4% | about 30–130 | 4k–49k |
| full/4/4, full/8/4 | 0.4–1.4% | about 100–300 | 4k–28k |
| full/12/6/2, full/20/10/2, full/30/15/2 | 1–4% | about 150–600 | 0.6k–6k |
| full/8/8, every fit and LR variant | about 3% | about 650 | 3k–5k |
| 25% of remaining claims | 7% | about 1,500 | 1.4k |
| full/12/12 | 10% | about 1,700 | 850 |
| full/16/16 | 23% | about 3,200 | 260 |
| full/24/24, 50% of remaining | about 52% | about 6,000 | about 44 |

So full/8/8 fits each iteration on about 650 effective rows out of about 21,000, and full/2/2 at 3e-4 on about 60.

This one mechanism fits most of what the screens found:
- **Sustained width wins:** larger inclusion probabilities give tamer weights.
- **full/2/2 is worst:** its weights are the most extreme.
- **96 fit steps help:** a tiny effective batch benefits from more draws.
- **Gains stop around 12–16 claims:** beyond about 10–20% ESS, wider expansion adds nothing.

It is a correlation across schedules, not yet a demonstrated cause. Stage A tests it directly.

### Why the regret weights can be changed without biasing targets

Under the current rule, a path's inclusion probability depends only on the traverser's own information:
- the guaranteed highest-regret claim comes from the traverser's regret network;
- the uniform draws depend only on legal-claim counts.

So every visit to one traverser information set carries the same weight. The targets are conditional regrets, so the weight does not change what the network should predict at any information set. It only changes how strongly the fit emphasises one information set against another. Unit or tempered weights therefore keep per-information-set targets unbiased. They do move fitting emphasis away from deep, rarely sampled sets, which matters with finite network capacity. That is an empirical question, not a correctness one.

Keep unchanged:
- the 1/p corrections inside each action value;
- the strategy-buffer weights. The opponent's average-strategy target depends on the traverser's sampling, which varies within the opponent's information set.

**This stops holding as soon as inclusion probabilities depend on the opponent's hand.** The current Q model sees both hands. Any Q-guided selection would make weights vary within a traverser information set, and then they are required for unbiased regression. Stage C deals with this.

## Stage A: regret-record weighting (three new arms)

**Recipe:** everything as in the screens. That is 69 claims, seed 17, from scratch, about 200k sampled own-claim edges per iteration, 1:4 roots, recursive Q256, 2048² regret networks, aggregate-then-clip conditional targets, O4 every 500 iterations, and depth-one CALL scoring. Only the regret-loss weighting changes.

| Arm | Expansion | Regret steps | LR | Regret-loss weight |
| --- | --- | ---: | ---: | --- |
| W1-8 | full/8/8 | 24 | 3e-4 | 1 |
| Wsqrt-8 | full/8/8 | 24 | 3e-4 | √w |
| W1-42 | full/4/2 | 24 | 3e-4 | 1 |

**References:** the existing first-screen runs, full/8/8 at 3e-4 (0.252 at 2,500 iterations) and full/4/2 at 3e-4 (0.351). These are the agreed references, not new controls. Run on the **first** 5090 so that time per iteration is comparable. If an arm looks promising, a tightly matched pair can follow later. Run each arm to 2,500 iterations, about 500M edges.

| Outcome | Meaning |
| --- | --- |
| W1-8 clearly beats the reference | Weight degeneracy was a real bottleneck. Adopt unit (or √) weights everywhere and rerun Stage B with them. |
| W1-42 closes most of its gap to full/8/8 | The "keep breadth down the tree" conclusion was mostly about weights, and the expansion question reopens. |
| Neither helps, or both hurt | The emphasis on deep information sets is useful, or something else limits learning. Keep the current weights. |

## Stage B: regret LR × fit steps (full/8/8)

The screens covered 24, 48 and 96 steps at LR 3e-4, and 24 steps at 1e-4, 6e-4 and 1e-3. Fill in the rest of a 3 × 3 grid, using the Stage A weighting:

| Steps \ LR | 3e-4 | 6e-4 | 1e-3 |
| ---: | --- | --- | --- |
| 24 | from Stage A | new | new |
| 48 | new | new | — |
| 96 | new | new | new |

If Stage A keeps the current weights, the three existing cells (24 at 6e-4, 24 at 1e-3, 48 at 3e-4) and the 96-step cell at 3e-4 are already done. Only the 48 at 6e-4, 96 at 6e-4 and 96 at 1e-3 cells are then needed.

Compare at equal sampled edges **and** equal wall time on the same host, including O4 and Q fitting. 96 steps makes an iteration about 1.9× as long, so a gain at equal edges can vanish at equal time.

Log the regret-fit movement ratio r = m/n per player. The current arms sit at about 0.3–0.4 (LR 1e-4) and 0.42–0.53 (LR 3e-4 and above). Check whether quality tracks r once the weights are fixed. If it does, r becomes the in-training signal an LR schedule could use, with a held-out version as proposed earlier.

## Stage C: additive Q-guided expansion (only after A and B)

**Rule:** Q only ever **adds** claims to the existing selection. It never replaces or overlaps it:
1. Select as now: `CALL` separately, the highest-regret claim, then 7 uniform draws without replacement from the rest.
2. Then add the q highest-Q claims **among those not already selected**, with q = 2 or 4.

Exact marginal inclusion probabilities are needed for the 1/p correction. The simplest construction with exact marginals is to reverse the order: Q's top q among the non-guaranteed claims get p = 1, and the 7 uniform draws come from the remaining n − 1 − q claims, so each has p = 7/(n − 1 − q). That is still purely additive: 8 + q claims in total, with no slot taken from the uniform draws. Log how often Q's picks would already have been the regret-guaranteed claim.

**Control:** the existing full/12/12 arm is the natural control for q = 4. It has the same total breadth, with the extra 4 claims uniform. That separates "Q chose well" from "more breadth".

**Weights:** the Q model sees both hands, so this arm must **keep** the current regret weights, whatever Stage A finds. Log ESS by depth. If ESS collapses, try guiding with traverser-only information instead.

## What 30 claims found about guided selection

None of the 30-claim tests ranked claims by Q value. They all allocated by the Q model's residual **uncertainty**, kept the top-2 regret guarantees, and kept a positive floor for every claim.

| Test | Regime | Result |
| --- | --- | --- |
| [Risk-guided expansion](../30_claim/2026-10-10_23-55-16_30_claim_risk_guided_expansion.md) | 30/12/6 caps, about 68% of edges expanded | No gain. Briefly ahead, then converged: 0.0207 against 0.0196 depth-two at 540 min. |
| [Decision-aware allocation](../30_claim/2026-10-11_11-25-31_30_claim_decision_aware_risk_allocation.md) | Same, plus a smaller budget where every claim looked dominated | Slightly worse: +0.0013 at 720 min, paired interval just excluding zero. |
| [Sparse edge selection](../30_claim/2026-10-13_02-56-48_30_claim_sparse_edge_selection.md) | full/4/2 at 30 claims: genuinely sparse | **Guided clearly better.** Paired differences were 0.013–0.017 at all four snapshots (15–60 min), each excluding zero, with fewer roots and edges. One seed, 60 minutes; both arms got worse from 30 to 60 minutes. |

So when most of the tree was expanded, guidance did nothing, as expected. In the one genuinely sparse test it helped clearly. That test guided by **uncertainty** (a 50% uniform floor, the rest by predicted Q-residual size, with clearly dominated claims down-weighted), not by Q value.

69 claims is sparse, so this is the most relevant precedent. It suggests a second Stage C arm that adds claims by predicted residual uncertainty rather than by Q value. That requires porting the 30-claim risk model to the 69-claim runner.

The full/4/2 test also ran at about 0.1% regret-weight ESS. Weight degeneracy may explain why both of its arms got worse late.

## Logging for every arm

- **Regret weights:** ESS, mean, max and the 99th percentile, by own-decision depth.
- **Fit diagnostics:** n, m, e and r per player, plus held-out fit gain if implemented.
- **Timing:** traversal, regret fit and strategy fit, plus Q refit and O4 wall time.
- **Stage C only:** inclusion probabilities, Q-pick overlap with the regret guarantee, and when Q becomes ready.

## Stage A checkpoint-format pilot

Stage A started on the first 5090 with the three arms rotating in 500-iteration blocks. It was paused after `W1-8` completed iteration 500 and published its O4 snapshot. After the checkpoint pilot, the rotation resumed with zstd checkpoints and the adaptive traversal-microbatch controller. `W1-8`'s first 500 iterations used a fixed batch; all later blocks use the controller, while the other arms use it from scratch. The saved `W1-8` gzip checkpoint is read losslessly and migrated on its next write; the other arms start with zstd. O4 still runs every 500 iterations with the same fitting recipe. Per-iteration policy-quality comparisons remain valid, but wall-time comparisons across that first batch change need care.

I loaded that actual checkpoint and round-tripped the same state through four lossless formats on the same VM. Write times include PyTorch serialization; read times include decompression and PyTorch loading. This is one warm-cache measurement, not a repeated disk benchmark. [Raw results](../../data/cfr69_stage_a_checkpoint_format_benchmark_20261015.json).

| Format | Write | Restore | Size |
| --- | ---: | ---: | ---: |
| Raw PyTorch | 8.7 s | 8.0 s | 10.68 GB |
| Current gzip level 1 | 76.7 s | 32.7 s | 1.73 GB |
| Raw then zstd level 1, four threads | 19.2 s | 16.6 s | 1.58 GB |
| Raw then zstd level 3, four threads | 17.0 s | 16.8 s | 1.59 GB |

Raw serialization is fastest but uses over six times as much persistent disk as gzip. The zstd pilot preserves or slightly improves compressed size while cutting measured write time by about 4 times and restore time by about half. The small level-1/level-3 reversal is not meaningful from a single measurement. A real save-and-resume smoke test passed for both weighting modes, as did migration from a temporary copy of `W1-8`'s gzip checkpoint. Production writes stream into zstd level 3 and atomically replace the destination; the old gzip checkpoint is retained as a migration backup.

## Implementation notes

- **Weighting option:** add `regret_record_weighting ∈ {inverse_path (current), unit, sqrt}`. Apply it to the stored regret-record weight or in the regret loss; within-set averaging in aggregate-then-clip can use the same weight. Leave strategy records unchanged. Checkpoint the setting, and default to the current behaviour.
- **Check before Stage A:** confirm on one frozen traversal that inclusion probabilities are a function of the traverser's features and legal count only, under the current rule. Each sampled node's p should be reproducible from (traverser features, legal mask, regret-net output).
- **Stage C:** implement Q's top-q picks as p = 1 additions, with exact uniform marginals on the rest. Fall back to the plain rule until Q passes its readiness gate.
