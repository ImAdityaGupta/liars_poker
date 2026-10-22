# Frozen B/J continuation-value benchmark

**22 October 2026.** The immutable benchmark is saved on the laptop at `artifacts/cfr69_frozen_value_benchmark_v1_20261022/`, with the same copy on the rented 5090. It measures the P1 payoff after a public three-claim history `(c,r,a)`, given both private hand types, with P1 following B and P2 following fixed B or J from that point. P2's immediate call payoff is determined exactly by the latest-claim truth bit; it is not a learned target.

The directory contains `states.npz`, `labels_0.npy`, `labels_1.npy`, and `manifest.json`. The manifest records generation parameters, counts, independent label streams, and SHA-256 hashes. [`build_cfr69_frozen_value_benchmark.py`](../../../scripts/build_cfr69_frozen_value_benchmark.py) generates it without overwriting a populated directory; [`check_cfr69_frozen_value_benchmark.py`](../../../scripts/check_cfr69_frozen_value_benchmark.py) checks hashes, shapes, legal claims, finite labels, and complete sibling action groups. The copied laptop files passed that check.

| Stratum | Leaves | How chosen | Independent-stream B/J RMSE |
| --- | ---: | --- | ---: |
| Mixed | 4,096 | M02 opening, B conditional raises, with forced legal alternatives | 0.0358 / 0.0342 |
| Uniform legal | 2,048 | Equal coverage of four third-claim index bands; random legal triples | 0.0295 / 0.0254 |
| Complete action groups | 17,968 | All legal P1 raises for 16 hand pairs at each of 32 selected first-response public roots | 0.0196 / 0.0173 |
| **All** | **24,112** | **512 complete hand-pair/root groups** | **0.0241 / 0.0219** |

Each leaf has **two independent 64-rollout B/J labels**. B and J share random draws *within* a stream for comparison, while the two streams use independent seeds. Labels are signed P1 payoff in `[-1,1]`. The RMSE between streams measures label reproducibility, not model error. `states.npz` stores hand indices, three claims, source stratum, latest-claim truth, and group IDs. Each complete action group also has its first-response public root, private hand pair, exact call payoff, and the reach weight used when selecting it. Those groups let us check action rankings and how a solver exploits value errors rather than relying on random-leaf RMSE alone.

The local audit in [`audit_cfr69_frozen_value_labels.py`](../../../scripts/audit_cfr69_frozen_value_labels.py) passed: all 24,112 saved truth bits and 512 exact root-call payoffs agree with the game engine; all 674 final-claim states have the exact forced-call payoff in both streams and both options; and 48 stratified nonterminal states give identical B/J payoffs under identical random draws in two continuation implementations. This supports the payoff signs and rollout mechanics. The implementations share policy files and the game truth table, so the audit does not establish that the frozen policies are intrinsically correct or remove Monte Carlo error on earlier leaves.

Treat this directory as **evaluation only**. New training datasets should exclude its exact states and, for a stronger generalization check, the 32 selected complete-action public roots. Compare feature variants, direct three-claim prediction, and one-step backup from a four-claim model on the same states and labels. Train the four-claim model on separately sampled four-claim states; its value cannot be read from the existing three-claim model. Report error by stratum and claim block, value error on solver-selected actions, action/menu rankings, and wall time including any frozen-policy query. The benchmark currently labels only B and J, so adding a new frozen responder requires a separate option column with its own manifest and seeds.

## Coverage review and proposed v2 (22 October; Claude)

[`audit_cfr69_frozen_value_benchmark_coverage.py`](../../../scripts/audit_cfr69_frozen_value_benchmark_coverage.py) produces every number below ([JSON](../../data/cfr69_frozen_value_benchmark_coverage_20261022.json)). It reads v1 and the local B, J and M02 files, and changes nothing.

Claims use card shorthand: 5h is "high 5", 55 a pair, 6655 two pair, 555 trips, 55566 a full house, 5555 quads.

### What v1 gets right

- The labels are the right target, checked against the game engine, with two independent streams. Their noise is far below model error.
  - The 128-rollout mean has noise SD 0.038 after a high-card or pair third claim, 0.021 after two pair, and under 0.004 from full houses on.
  - The 1M-leaf model's errors are about 0.2–0.35.
- **The exact call term can be split off without new labels.** Each rollout adds the exact payoff of every call and samples only the raises. So `label − P(call)·(2·truth − 1)` is exactly the raise part, using one forward pass of B or J for P(call). A model that predicts only the raise continuation can be scored on v1 as it stands.

### Problem 1: the mix of states is far from real play

"Real play" here means the exact reach of P1's third claim under M02's opening, B's first P2 reply and M02's first response. That covers 54.4% of games; the rest end before a third claim.

| P1's third claim | Share in real play | B raises instead of calling (real play) | Share of v1 | v1 states |
| --- | ---: | ---: | ---: | ---: |
| High card or pair (1h–66) | **47.6%** | 71% | 3.6% | 857 |
| Two pair | 30.6% | 41% | 16.0% | 3,855 |
| Trips | 15.1% | 37% | 9.3% | 2,233 |
| Full house | 6.6% | 22% | **56.2%** | 13,559 |
| Quads | 0.1% | 0% | 15.0% | 3,608 |

- **Most of v1 is states where the label is almost exactly the call term.** B calls with probability above 0.99 in 68% of v1 states (J: 50%), against 7.5% of third claims in real play.
- Across v1, the exact call term explains **82%** of B's label variance and **88%** of J's. A model that learned little beyond the latest-claim truth bit would already post a good overall RMSE.
- **The difficulty is in the claims real play reaches most.** The SD of B's raise part, by third-claim family:

  | Third claim | Raise-part SD |
  | --- | ---: |
  | High card or pair | 0.45 |
  | Two pair | 0.40 |
  | Trips | 0.32 |
  | Full house | 0.12 |
  | Quads | 0.003 |

- **The training sampler has the same skew.**
  - The mixed stratum comes from `sample_leaves` in [`train_cfr69_nested_leaf_values.py`](../../../scripts/train_cfr69_nested_leaf_values.py), the sampler behind the 1M-leaf training set. It replaces half of P1's third claims with a uniformly random legal raise, and a quarter of P2's raises too.
  - Even this "realistic" stratum has only 13.2% high-card or pair third claims, and 38.7% full houses.
  - The earlier models were therefore trained mostly on easy states. This may be part of why early-claim error stayed high.

### Problem 2: the groups vary the P1 hand along with the P2 hand

The solver makes two kinds of decision, and each averages over the opponent's hidden hand:
- P1 chooses its third claim for its own hand, weighting P2's possible hands by how likely they are at that root.
- P2 chooses B, J or call for its own hand, weighting P1's hands the same way.

v1's 512 groups are one hand pair each. At a root, the 16 pairs cover 9–16 distinct P1 hands, and no P1 hand appears with more than 4 P2 hands. Neither decision's average can be formed. Ranking third claims within one deal is the "both hands known" ranking that the [handoff](2026-10-22_01-14-58_69_claim_continuation_value_model_handoff.md) warns is not a solver quantity.

### Smaller issues

- **Roots:**
  - The 16 highest-reach roots (55→66, 44→55, 44→66, 6h→66, …) cover 29.3% of games.
  - The other 16 cover 0.3% between them, including 55→3333 and 66→1111.
  - Their quads groups have 1–5 actions, all near-certain calls. That's useful as a stress test, but they make up a quarter of the groups.
- **Near-ties:**
  - In groups with at least two actions, the median gap between the best and second-best third claim is 0.023 for B and 0.011 for J.
  - In 52% (B) and 57% (J) of groups that gap is within twice the noise of a difference.
  - The best action differs between the two label streams in 8 (B) and 14 (J) of 496 groups.
  - Siblings don't share random numbers, so their differences carry the full noise of both labels.
- **Missing fields:**
  - Mixed and uniform states have no reach weight.
  - No leaf stores B's or J's call probability. It can be recomputed, but the benchmark should pin it.

### Until v2 exists: how to report results on v1

1. Report error by third-claim family. Do not report a single RMSE over all 24,112 states.
2. Add a family-reweighted RMSE that uses the real-play shares above.
3. Report raise-part error, `(prediction − call term)` against `(label − call term)`, on states where P(call) ≤ 0.99.
4. For the groups, report value lost: the held-out label of the best third claim minus that of the model's chosen claim. Don't use rank agreement.

   Weight groups by `group_reach`, and show the 16 high-reach roots separately.

### Proposed v2

Put v2 in a new immutable directory and leave v1 untouched. Labels are cheap: v1's 24,112 states × 64 rollouts × B and J took about 4 s per stream on the 5090. A few hundred thousand v2 leaves at 128 rollouts is minutes.

**Strata**

| Stratum | What it contains | Suggested size | What it measures |
| --- | --- | ---: | --- |
| A. On-policy leaves | `(h1, h2, c, r, a)` sampled exactly from the current play: the solver's opening and first response and B's first reply (M02 now; recorded in the manifest) | 20k | Error where play actually goes; reach-weighted RMSE |
| B. P1 decision groups | About 24 roots by reach, with at least 8 after a high-card or pair raise. At each root, 4 P1 hands by reach. Every P2 hand with nonzero posterior at that root, and every legal third claim | ~500k leaves | The value of each third claim for a P1 hand, averaged over P2's possible hands; value lost by the model's choice; overestimation of the chosen claim |
| C. P2 menu groups | About 24 reached `(c, r, a)` nodes from stratum B. At each, 4 P2 hands, every P1 hand with nonzero posterior, both options | ~50k leaves | B-versus-J choice for each P2 hand, averaged over P1's hands; value lost by the model's choice |
| D. Coverage | Uniform legal triples, as in v1, labelled separately | 4k | Behaviour off the path of play; reported, never pooled |

**Labels and stored fields**
- Two independent streams of 128 rollouts per option.
- Inside a group, all siblings sharing a hand pair use **the same random draws**: the draws are keyed by stream, hand pair and rollout, not by leaf. Differences between third claims are then much less noisy than the labels themselves.
- Per leaf, store:
  - stratum, group, root;
  - reach weight and posterior weight within its group;
  - the latest-claim truth bit;
  - B's and J's immediate call probabilities, and the exact call term.
- Optionally, also store the per-rollout mean of call weight by final claim and caller: a 69-entry signed vector per option, in float16.
  - This lets a model that predicts where the continuation ends be trained and checked against the same states.
  - It is roughly 150 MB at 500k leaves.
- The manifest pins policy hashes for B, J and the play policy, the root and hand lists, seeds, and an exclusion list. Training sets must exclude v2's roots and hand pairs, as well as v1's states and roots.

**Standard report for any value model**
1. Error by third-claim family, reach-weighted overall, and raise-part only (stratum A).
2. Third-claim values for each P1 hand, averaged over P2 hands, with value lost and optimism at the chosen claim (stratum B).
3. P2 option choice for each hand, averaged over P1 hands, with value lost (stratum C).
4. Wall time per value query, including any B or J forward passes. This covers direct prediction, prediction of the raise part only, and one-step backup from a four-claim model.

**Training data should change the same way.** Sample states as current play would, with optional tempered exploration recorded as importance weights, instead of replacing half the third claims uniformly. For one-step backups, sample four-claim states by taking P2's next step from stratum-A-like three-claim states, so they match what the backup will query. Keep separate B and J heads, because under J, P2 keeps following J.

## Frozen v2 generated from M03 (22 October)

The new immutable dataset is at `artifacts/cfr69_frozen_value_benchmark_v2_20261022/` on the laptop and the 5090. It contains `states.npz`, two independent `labels_*.npy` streams and `manifest.json`. The manifest pins the M03 2,000-update opening/first-response snapshot, B/J policy hashes, generation parameters and file hashes. The continuation target remains **P1=B and P2=B or J from the third claim onward**; it does not include an R responder. Each of the two streams uses 128 rollout draws per leaf. Call payoffs are exact within each rollout; all sibling actions of a private deal share draws keyed by stream, hands, replicate and turn. [`build_cfr69_frozen_value_benchmark_v2.py`](../../../scripts/build_cfr69_frozen_value_benchmark_v2.py) generated the data, and [`check_cfr69_frozen_value_benchmark_v2.py`](../../../scripts/check_cfr69_frozen_value_benchmark_v2.py) verified the VM and copied laptop files.

| Stratum | Leaves | Decision measured |
| --- | ---: | --- |
| M03/B on-policy third claims | 20,000 | Value where this particular play policy reaches the cut, conditional on reaching it. |
| P1 decision groups | 612,364 | Every legal third claim at 24 selected `(c,r)` roots, four high-reach P1 hands per root, and **every compatible P2 hand** for each. |
| P2 menu groups | 26,996 | Three reached third claims per selected root, four high-reach P2 hands per triple, and **every compatible P1 hand** for each. |
| Uniform legal coverage | 4,000 | Separate off-path diagnostic, equal counts across five claim families. |
| **Total** | **663,360** | 96 complete P1 decision groups and 288 P2 menu groups. |

Eight of the 24 roots are the highest-reach roots with a high-card or pair P2 raise; the remaining roots have the highest reach overall. The selected roots together have 47.3% unconditional whole-game reach under M03's opening and B's first reply. Within each P1 group, `conditional_weight` is the posterior over compatible P2 hands given the root and P1 hand. Within each P2 group it is the posterior over compatible P1 hands given the entire triple and P2 hand, **including M03's probability of choosing the third claim**. Group metadata stores the unconditional reach of the corresponding root/hand event. These are the weights needed to average values before comparing actions or menu options. The four chosen own hands are a reach-focused sample, not all own hands.

`states.npz` also pins the latest-claim truth bit, both policies' P2 call probabilities and exact call terms. This permits call-plus-predicted-raise models without repeating a policy query during scoring. The checker recomputed every truth bit from the game engine and verified all files, legal histories, group completeness, posterior sums, final-claim payoffs and policy hashes available on the laptop. The independent-stream RMSE over **all** leaves is 0.0199 for B and 0.0167 for J; that pooled number is dominated by late, easy actions and should not be a model-selection metric.

The 20,000 reached-play leaves comprise 23.75% high-card/pair, 39.86% two pair, 20.96% trips, 15.01% full house and 0.43% quads. This differs from the M02 reach quoted in Claude's review because v2 deliberately pins the later M03 policy. Independent-stream RMSE on the reached high-card/pair leaves is 0.0523/0.0549 for B/J, versus 0.0123/0.0047 at full houses. [`report_cfr69_frozen_value_v2.py`](../../../scripts/report_cfr69_frozen_value_v2.py) reproduces the stratum and family breakdown.

**How to score models.** Report reached-play error by claim family and as an aggregate **within the on-policy stratum**. For P1 groups, first average each action's predicted and labelled values over P2 hands with `conditional_weight`; compare the solver-selected action's held-out value with plausible alternatives and report optimism on the selected action. For P2 groups, average B/J values over P1 hands before ranking the two options. Show results by root reach, especially early-claim roots. The uniform stratum remains separate. Subtracting the same exact call term from both full-value prediction and label does not change their error; train a raise-contribution model and reconstruct the full value to test that decomposition. Close action gaps need extra independent rollouts: taking the maximum of noisy held-out labels as an oracle introduces selection bias. Report query and backup wall time alongside decision quality.

The v2 labels are **evaluation only**. Training examples should exclude exact benchmark states, and preferably its selected public roots when testing generalization across roots. Excluding all hand-pair types globally would discard much of the game and is unnecessary. The benchmark is snapshot-specific; a later M04/M05 policy may warrant a new held-out on-policy stratum, kept as a separately versioned dataset.
