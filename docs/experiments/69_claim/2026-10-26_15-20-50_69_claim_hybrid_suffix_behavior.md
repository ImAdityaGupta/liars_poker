# B versus the learned hybrid: behavior from each player's third decision

## Question and scope

How do the actual continuation policies differ from B: calls, raise sizes,
randomization, and probabilities at particular public histories?

This is a direct policy-distribution audit, following the approach in the
[M-series behavior report](2026-10-22_02-04-36_69_claim_nested_m02_policy_comparison.md).
It does not compare whole-game strength after grafting a suffix onto M10/R06.
Those prefixes were optimized with B continuations, so such a graft would be
a limited compatibility check, not a fair test of the best early policy we
could build for a new suffix. B is not mathematically guaranteed to win that
graft comparison either.

Policies: pinned **B**, and the fully trainable hybrid's published average
neural policies at **update 12,500**. Only P1's third decision onward and
P2's third decision onward enter the behavioral statistics. Earlier hybrid
tables are used only to generate the hybrid reference trajectories.

## Main finding

The suffixes have changed substantially at the action level, but not by
uniformly becoming more deterministic or raising more frequently:

- About **15% mean total variation** between B and the hybrid at identical
  reached histories and private hands.
- **Slightly more calling overall**, especially at P1's third decision.
- **Slightly higher action entropy overall**, particularly for P2.
- **Larger raises conditional on raising**, by roughly 0.3–0.5 claim positions
  overall, with larger changes in some later subsets.
- Raises are about **1.7–2.0 percentage points more often true** on the hybrid
  reference distribution. This describes actions, not their strategic quality.

The broad pattern survives changing the reference trajectories from hybrid
self-play to pure-B self-play. Thus it is not explained just by the hybrid
opening on high cards more often.

## Method: identical inputs and common reach weights

Generate **131,072 deals per reference panel**, correctly sampled from the
joint chance distribution with card removal:

1. **Pure B self-play** from the beginning.
2. **Hybrid self-play** from the beginning.

At every reached later decision, query both B and the hybrid using exactly
the same public history and the acting player's private hand. Neither query
receives the opponent's hand. Both rows are weighted by the same reference
trajectory's surviving probability mass. Only the reference policy determines
subsequent trajectory states; this is not a switch-policy win-rate experiment.

CALL branches are integrated exactly and continuing raises are sampled.
All action probabilities are integrated when computing local metrics, rather
than measuring only the sampled action. Third decisions are reported separately
from fourth-and-later decisions. In pooled summaries, each reached decision
contributes its reach weight; one long game can contribute several decisions.

Uncertainty is computed by clustering all visits from the same sampled deal.
Ratio-estimator 95% CIs include numerator/denominator covariance; paired
differences use the identical sampled contexts. These quantify context-sampling
noise, not uncertainty from training or the choice of reference policies.

## 1. Aggregate later-policy behavior

**Hybrid self-play states**, querying both policies on those same states:

| Metric | P1 B | P1 hybrid | P2 B | P2 hybrid |
|---|---:|---:|---:|---:|
| Call probability | 58.998% | **60.661%** | 65.035% | **65.447%** |
| Action entropy, bits | 1.1084 | **1.1363** | 0.8985 | **0.9608** |
| Entropy / maximum legal-action entropy | 0.1995 | 0.2045 | 0.1684 | 0.1795 |
| Mean largest action probability | 75.605% | 75.701% | 80.908% | 79.145% |
| Mean raise jump, conditional on raising | 11.938 | **12.276** | 13.201 | **13.647** |
| Raise-only entropy, bits, weighted by raise probability | 1.5190 | 1.5799 | 1.3715 | 1.4042 |
| Raise true on the actual deal, conditional on raising | 48.729% | **50.451%** | 46.472% | **48.450%** |
| Mean action-row TV between B and hybrid | — | **14.802%** | — | **15.520%** |

Paired call-rate changes: **P1 +1.663 pp [1.568, 1.757]**;
**P2 +0.412 pp [0.246, 0.577]**. Paired entropy changes:
**P1 +0.02798 bits [0.02521, 0.03075]**;
**P2 +0.06228 bits [0.05794, 0.06662]**.

Entropy here is the average entropy **inside individual information sets**,
including CALL. It is not entropy of the pooled action histogram, and it
does not measure how much information actions reveal about private hands.
Higher entropy need not mean better play. P1's mean largest action probability
is almost unchanged despite its slightly higher entropy, so “less peaked”
would be too broad a description of P1.

Raise jump means the new claim's index minus the previous claim's index;
larger jumps can cross family boundaries. Raise truth uses the held-out hidden
hand for analysis only. The actor does not know that truth when choosing.
An increased truth rate is not automatically good: well-calibrated bluffing
can be strategically important.

### Reference-distribution check

On **pure-B self-play states**, the same comparisons are:

| Metric | P1 B → hybrid | P2 B → hybrid |
|---|---:|---:|
| Call probability | 59.859% → 61.653% | 64.910% → 65.652% |
| Action entropy, bits | 1.0667 → 1.0886 | 0.8751 → 0.9172 |
| Conditional raise jump | 12.691 → 13.006 | 13.927 → 14.450 |
| Conditional raise truth | 49.604% → 51.296% | 47.585% → 49.224% |
| Mean action TV | 14.708% | 15.017% |

## 2. Third decisions versus later decisions

![Calls, entropy and raise sizes at matched later contexts](../../figures/cfr69_hybrid_suffix_behavior.png)

The hybrid-state panel gives:

| Decision group | Call B → hybrid | Entropy B → hybrid, bits | Raise jump B → hybrid | Action TV |
|---|---:|---:|---:|---:|
| P1 third | 56.687% → 58.764% | 1.167 → 1.192 | 11.784 → 12.047 | 14.874% |
| P1 fourth+ | **73.692% → 72.718%** | 0.733 → 0.784 | **13.555 → 14.478** | 14.340% |
| P2 third | 63.813% → 64.275% | 0.928 → 0.996 | 13.201 → 13.658 | 15.636% |
| P2 fourth+ | 76.782% → 76.709% | 0.614 → 0.618 | 13.195 → 13.487 | 14.411% |

P1 is more willing to call at its third decision, but **less willing to call
at its fourth and later decisions**, where its raises also jump further.
P2's entropy increase is concentrated at its third decision. Its fourth+
raise-only entropy actually falls, from **1.268 to 1.133 bits**, despite
nearly unchanged overall entropy. That is one reason not to summarize the
entire suffix as uniformly more or less random.

Reference reach: P1 gets its third decision in **38.135%** of hybrid self-play
games and P2 in **15.725%**. In pure-B self-play these figures are **31.720%**
and **13.473%**. These are different reference matchups from the earlier
M10+B/R06+B starting-pair audit; their percentages should not be substituted
for those earlier numbers.

## 3. Which public histories change?

![Third-decision action changes at influential sampled public histories](../../figures/cfr69_hybrid_suffix_root_changes.png)

Roots are ranked by **reference reach × mean private-hand action TV**. The
heatmap then aggregates action differences into CALL and claim families using
the same reached private-hand weights for both policies. Each row describes
the acting player after the displayed sequence of raises.

Examples from the hybrid-state panel:

- **P1 after `6h → 55 → 66 → 6655`:** CALL rises **4.55 pp**;
  raising to trips fives (`555`) falls **6.36 pp**; raising to sixes full of
  fives (`66655`) rises **2.29 pp**. This history has about **0.177%**
  unconditional reference reach and 10.9% mean action TV.
- **P2 after `6h → 33 → 44 → 333 → 33344`:** CALL falls **11.73 pp**;
  raising to fours full of threes (`44433`) rises **21.62 pp**; raising to
  quads threes (`3333`) falls **10.63 pp**.
- **P2 after `6h → 33 → 55 → 333 → 33355`:** CALL falls **15.61 pp**,
  while raising to fives full of threes (`55533`) rises **26.87 pp**.

These examples show redistribution between specific raises, not simply an
across-the-board call-frequency change. The P2 example roots individually
have only about **0.01%** reach, so their sampled hand mixtures are less
precisely estimated than the aggregate metrics. They illustrate policy
differences; they do not identify which differences improve exploitability.

## 4. Implications for a continuation-based series

There is enough behavioral difference to make a new frozen suffix an
interesting candidate, while aggregate statistics do not establish that it
is stronger. A reasonable next experiment is to freeze one published suffix
and **reoptimize the early tables for it**, rather than require it to win
when appended to early tables optimized for B.

Keep **B as an opponent menu policy**, alongside exact CALL and whichever
other opponents are chosen. This does not require choosing between B and the
hybrid as our own suffix. The defender's suffix is the single frozen hybrid
version throughout that series, so its existing continuation columns remain
valid as new opponent columns are added.

### Reuse the work to assess the stronger attacker

For a **P2** series, construct the new suffix's continuation column against
the full frozen **D1(current hybrid P2)**. With that column available:

1. Hold the **current hybrid's P2 early tables fixed**, optimize the
   attacker's early play, and independently replay the resulting attacker.
   This answers whether the present hybrid P2 gain survives the stronger test.
2. Reuse the same column as a menu option while solving new P2 early tables.

Merely training a new early defender against B/CALL does not answer the
current hybrid's own-D1 question. Including its responder and explicitly
scoring the current frozen policy makes the table investment serve both
purposes. An M-style P1-only table build does not by itself test P2's weakness.

### Cost context

This machinery is established. Historical M measurements include a new full
responder column in **3,843 seconds (64 minutes)** for R1 and **3,226 seconds
(54 minutes)** of parallel work for R7. Earlier 1,000-update solves took
**168 seconds**; M08's larger solve took **1,552 seconds (26 minutes)**.
M04–M07 transitions were about **two hours** by final-evaluation timestamps.
See the [M report](2026-10-22_02-04-36_69_claim_nested_m02_policy_comparison.md)
and [M09 continuation record](2026-10-23_06-16-00_69_claim_nested_m09_continuation.md).

The R-style four-claim problem is larger: its documented timing pilots
projected **about 2.7 hours per responder column** and **26–64 minutes** for
a 2,000-update solve with eleven menu options. Those are historical projections,
not new measurements for this suffix. After values exist, optimizing the
attacker itself can be much cheaper: the recorded B/CALL R diagnostic used
**253 seconds** for optimization plus **2.17 seconds** for independent replay.
See the [R report](2026-10-24_16-57-57_69_claim_r_two_decision_meta_loop.md).

The new suffix is ordinary frozen neural inference, so this does not invoke
recursive CFR during rollouts. Existing B-suffix value columns cannot simply
be reused for the changed defender continuation. Actual costs depend on the
new continuation paths and responder; no new table build was launched here.

## Artifacts and checks

- [Raw metrics, CIs and root probabilities](../../figures/cfr69_hybrid_suffix_behavior_12500.json).
- GPU audit: `scripts/analyze_cfr69_hybrid_suffix_behavior.py`.
- Plotter: `scripts/plot_cfr69_hybrid_suffix_behavior.py`.
- Snapshot: `artifacts/cfr69_hybrid_both_20261026/snapshots/00012500i`.
- Two panels, 131,072 deals each; batch 4,096; seed `2026102617`.
- Action probabilities sum to one; illegal raises have zero probability;
  every sampled trajectory's integrated terminal mass sums to one.
- Runtime including model loading and metric aggregation: **8.46 seconds**
  on the existing 5090. No local game simulation was used.
- Training was briefly checkpointed at update **12,811** for the GPU audit,
  resumed with unchanged settings, and verified advancing past **12,826**.

Related: [whole-policy overnight comparison](2026-10-26_13-49-32_69_claim_hybrid_overnight_results.md).
