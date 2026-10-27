# 18e O4 policy: small probability tails versus meaningful mixtures

**Follow-ups:** the [75-minute audit](#follow-up-75-minute-o4-snapshot) repeats the threshold sweep; the [90-minute early-policy comparison](#early-probabilities-through-90-minutes) asks whether mixtures are settling toward simple numbers. The original figure and analysis refer to 15 minutes.

## Snapshot and question

Inspect the latest completed O4 snapshot at the start of this audit:
**15 measured training minutes, update 4,722**, exact exploitability
**0.0062753167**. Source:
`artifacts/cfr18e_ramp8m_20261027/ramp8m/policy_snapshots/0015m/average_policy`.
Training continued unchanged on the VM. This is an early policy, not the final
20-hour result; later snapshots may behave differently.

The question is whether remaining exploitability is mostly avoidable probability
leakage near 0%/100%. We compile the frozen neural policy once, change its action
probabilities in memory, and calculate **a fresh full exact best response in both
seats for every variant**. CALL and EXACT remain separate legal actions.
No source policy or production dashboard score is replaced.

## Exact rounding experiment

![Exact exploitability after rounding, and P1 opening probabilities](../../figures/cfr18e_policy_tails_0015m.png)

| Transformation | Exact exploitability | Change from original | BR(P1) wins | BR(P2) wins |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.00627532 | +0.0% | 56.17344% | 44.45409% |
| Drop <0.01% | 0.00616015 | -1.8% | 56.16509% | 44.45093% |
| Drop <0.1% | 0.00542053 | -13.6% | 56.10558% | 44.43647% |
| Drop <0.5% | 0.00589775 | -6.0% | 56.07032% | 44.51945% |
| Drop <1% | 0.00658878 | +5.0% | 56.07704% | 44.58184% |
| Drop <2% | 0.01071367 | +70.7% | 56.27237% | 44.79900% |
| Snap ≥99% | 0.00618110 | -1.5% | 56.16966% | 44.44845% |
| All argmax | 0.34835165 | +5451.1% | 79.45055% | 55.38462% |

“Drop” sets each legal action below the cutoff to zero, then renormalizes the
remaining probabilities. “Snap ≥99%” makes a row deterministic only when one
action already has at least 99% probability. “All argmax” makes every decision
deterministic. All transformations apply to both players and all public histories.
There is no evaluation sampling CI: this is exact tree evaluation, subject to
numerical precision. The original score reproduced the published evaluator exactly.

**Conclusion:** trimming below 0.1% removes about **13.6%** of the original gap.
This identifies a useful small-tail component, but does not explain most of the
remaining exploitability. More aggressive pruning worsens the score. This finite
sweep does not rule out more selective, state-dependent cleanup; neither does it
establish a universally useful cutoff for later snapshots.

## What the policy actually does

The heatmap above shows the opening for every private rank hand. Some examples:

- Holding **1,2**: high 4 **71.11%**, pair 3 **10.26%**, pair 2 **9.14%**,
  pair 1 **3.28%**, plus smaller high-card claims and other raises.
- Holding **2,2**: pair 2 **64.76%**, high 4 **17.76%**, with several smaller
  high-card choices. A blanket deterministic conversion is a substantial change.
- Holding **4,4**: high 4 **98.69%**. Some opening rows are already near-pure.

Examples at subsequent decisions, selected by reach against the original
policy's exact best responder:

- **P2 holds 1,2 after high 4:** CALL **48.37%**, pair 4 **46.31%**, pair 1
  **3.64%**, pair 2 **1.62%**. The two main actions are far from 0%/100%.
- **P2 holds 1,3 after high 4:** CALL **60.06%**, pair 4 **33.11%**, pair 1
  **5.05%**, pair 3 **1.69%**.
- **P1 holds 2,3 after high 4 → pair 4:** CALL **99.99913%**. The policy has
  already learned an effectively deterministic decision here.

These are observed distributions, not a proof that each displayed mixture is
the equilibrium mixture. Some actions could be nearly indifferent; probability
distance from a pure action does not measure its contribution to exploitability.

## Reach-weighted policy shape

Weight infosets by exact chance-and-policy reach, using correct card-removal
weights. Percentages below are shares of a player's **decision visits**, not
shares of all stored rows or percentages of games. Each seat's exact-BR panel
uses its own attacker in a separate matchup.

| Context | Seat | Expected decisions/game | Visits with max action ≥99% | Visits with max action <95% |
| --- | --- | ---: | ---: | ---: |
| Self-play | P1 | 1.674 | 10.70% | 73.44% |
| Self-play | P2 | 1.093 | 14.69% | 82.88% |
| Against own exact BR | P1 | 1.651 | 6.21% | 76.55% |
| Against own exact BR | P2 | 1.467 | 6.10% | 91.84% |

In self-play, EXACT ends **27.25%** of games;
CALL accounts for the rest, up to numerical rounding. EXACT is meaningfully
used, not just an extra output with negligible probability.

## Evidence and practical implication

- [Full numerical audit, opening rows and example infosets](../../data/cfr18e_policy_tails_0015m.json).
- Audit: `scripts/analyze_cfr18e_policy_tails.py`; report/figure:
  `scripts/report_cfr18e_policy_tails.py`.
- CPU-only, one numerical thread; no training pause, new learning or GPU rollout.
- Each variant checks legal actions and normalized rows. The original exact
  score must match its recorded value within 1e-7 before proceeding.
- [Parent training experiment](2026-10-27_00-12-00_18e_ramp8m.md).

Keep the unmodified O4 policy as the production result. Probability trimming is
an inexpensive evaluated postprocessing candidate, not evidence that training
only needs to push every action to zero or one. The remaining gap may combine
incorrect support, inaccurate mixture weights, and neural average-fit error;
this audit does not separate all three.

## Follow-up: 75-minute O4 snapshot

At the user's next request, the latest completed O4 snapshot was **75 measured
training minutes / update 13,868**. We pinned that snapshot throughout this
audit, while training continued. Source:
`artifacts/cfr18e_ramp8m_20261027/ramp8m/policy_snapshots/0075m/average_policy`.

Again, set probabilities **strictly below** the threshold to zero and
renormalize the surviving probabilities independently at every infoset, for
both players. This includes CALL and EXACT when legal. This is removal of
small probabilities, not an upper cap on large probabilities. Every variant
starts from the original policy, and gets newly optimized full exact best
responses in both seats.

| Remove probabilities below | Exact exploitability | Change from original |
| --- | ---: | ---: |
| No change | 0.001803711 | — |
| 0.01% | 0.001762320 | −2.29% |
| 0.025% | 0.001714461 | −4.95% |
| **0.05%** | **0.001688248** | **−6.40%** |
| **0.1%** | **0.001721799** | **−4.54%** |
| 0.2% | 0.002022767 | +12.14% |
| 0.3% | 0.002100466 | +16.45% |
| 0.5% | 0.002375359 | +31.69% |
| 1% | 0.006217431 | +244.70% |

**Yes, 0.1% still helps, but less than before.** It removed 13.6% of the gap
at 15 minutes and removes 4.5% here. **0.05% is the best tested cutoff** on
this snapshot; we have not established an optimum between grid points or a
cutoff that will remain best later. At 0.2% and above, trimming is harmful.
Small tails are a modest part of the current residual, and larger cutoffs
remove strategically useful mixing.

For the best tested variant, the two BR win rates change from
**55.9418448% / 44.2385264%** to **55.9338781% / 44.2349467%**: both target
seats improve. At 0.1%, the first BR win rate falls to 55.9330702%, but the
second rises to 44.2391097%; the combined score still improves. The combined
metric alone need not imply improvement in both seats.

The original score exactly reproduced **0.0018037114440991875**. Legal-action
and row-normalization checks passed throughout. The CPU-only audit took
**168.8 seconds**, with roughly 17 seconds per exact evaluation after setup;
there are no Monte Carlo CIs. Training and published policy files were unchanged.
These are evaluated transformations; no trimmed playable policy was exported.

- [Complete numerical results, including each seat](../../data/cfr18e_policy_tails_0075m.json).
- VM results: `artifacts/cfr18e_policy_tails_0075m/summary.json`.
- Reproduce with `scripts/analyze_cfr18e_policy_tails.py`, using
  `--expected 0.0018037114440991875 --thresholds 0.0001 0.00025 0.0005 0.001 0.002 0.003 0.005 0.01 --thresholds-only`,
  plus the source `--policy` and a separate `--output` directory.

## Early probabilities through 90 minutes

The next request concerns actual action probabilities, especially at early
nodes, rather than another exploitability sweep. The latest completed O4 at
inspection was **90 minutes / update 15,092**, exact exploitability
**0.0015522663**. We compare all six completed O4 snapshots from 15 through
90 minutes, enumerating all ten hands at the opening, all 18 first-claim
histories, and all 153 two-claim histories. Self-play reach uses exact joint
hand multiplicities, card removal and the policy's action probabilities.
These are network probabilities, not frequencies estimated from sampled games.

![Early probabilities across O4 snapshots](../../figures/cfr18e_early_probabilities_0090m.png)

### Some stable, simple-looking values

| Situation and action | 30 min | 60 min | 90 min | Candidate simple value |
| --- | ---: | ---: | ---: | --- |
| P1 holds 1,3; opens High 4 | 74.81% | 74.85% | 75.06% | 3/4 |
| P1 holds 2,3; opens High 4 | 75.07% | 75.00% | 75.13% | 3/4 |
| P2 holds 2,4 after High 4; raises Pair 4 | 49.75% | 50.10% | 49.87% | 1/2 |
| P2 holds 1,4 after High 4; raises Pair 4 | 59.57% | 59.46% | 59.81% | 3/5 |
| P1 holds 4,4; opens High 4 | 99.41% | 99.76% | 99.85% | 1 |

P2's **whole reply distribution with 1,4 after High 4** is also suggestive:
at 90 minutes, Pair 1/2/3/4 get **19.52% / 10.79% / 9.86% / 59.81%**,
with about 0.02% elsewhere. That resembles **20/10/10/60**, although the
Pair-2 component has moved *away* from 10% since 30 minutes (10.22%).
These are clues, not proof that this exact vector is an equilibrium mixture.

### Other important mixtures do not support that conclusion yet

| Situation and action | 15 min | 45 min | 90 min |
| --- | ---: | ---: | ---: |
| P2 holds 1,2 after High 4; CALL | 48.37% | 45.31% | 43.70% |
| P2 holds 2,3 after High 4; CALL | 79.67% | 88.16% | 91.04% |
| P1 holds 3,4 after High 4 → Pair 4; CALL | 33.73% | 34.09% | 35.26% |
| P1 holds 2,4 after High 4 → Pair 4; CALL | 30.71% | 32.41% | 32.39% |
| P1 holds 1,1; opens Pair 1 | 25.87% | 35.30% | 38.37% |

In particular, the 3,4 CALL/EXACT mixture initially looked almost like
**1/3 versus 2/3**, but CALL is now moving farther above 1/3. The 2,4
CALL probability has stayed around **32.2–32.4%** since 30 minutes, rather
than clearly closing on 33.33%. Calling every nearby number a simple fraction
would hide this evidence. The three High-4 reply contexts with 1,2 / 1,3 / 2,3
each account for roughly 10.5% of self-play games at 90 minutes; these are
frequent situations, not obscure low-reach examples.

**Interpretation:** some early probabilities already look strikingly close to
simple fractions and are stable across snapshots. The whole early strategy
does not yet look like a converged collection of simple fractions. Small
action tails continue shrinking, several substantive mixtures keep moving,
and a low global exploitability need not pin down every individual mixture.
Finite zero-sum games with rational payoffs admit rational equilibria, but
the denominators need not be small and equilibrium strategies need not be
unique. The relevant mixing conditions depend on both players' ranges and
card-removal weights. These observations motivate deriving indifference
conditions for a few stable rows; they do not justify snapping them to round
numbers without evaluating the changed complete policy.

Evidence: [selected numerical trajectories and all opening distributions](../../data/cfr18e_early_probabilities_0090m.json).
The complete 172-history panel is stored locally and on the VM as
`artifacts/cfr18e_early_probabilities.json`. Scripts:
`scripts/inspect_cfr18e_early_probabilities.py` (batched CPU inference;
cross-checks against `action_probs`) and
`scripts/report_cfr18e_early_probabilities.py` (figure and curated extract).
No new training or policy modification was involved.
