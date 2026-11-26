# C4: where the extra million edges went

Read-only audit on 24 November, 15:56 UTC. No GPU solves, new games, queue
changes, or modifications to frozen C4. Source: verified saved opening metadata
from `five_search_20261124/openings/opening4ply_plus1m` on VM61054688.

## Current allocation

C4 starts with **1,024,235 edges** covering four plies uniformly. It adds
**1,048,574 edges**, ending with **2,072,809**.

| Stage | Selection updates | Expanded frontier positions | Added edges |
|---|---:|---:|---:|
| First | 16 | 825 | 524,287 |
| Second | 16 | 471 | 524,287 |

Each expansion includes every legal action for the next two plies, including
CALL terminals. Existing real-action regrets transfer across growth; policy
averaging restarts. After growth, 4,096 final CFR+ updates produce the saved
realization-weighted average policy. Played decisions remain committed through
the saved tree.

**All 1,296 expansions were from ply four to ply six. None extended a ply-six
frontier to ply eight.** The second stage selected additional ply-four
positions. Thus this run tested broader selective six-ply coverage, not repeated
deepening of promising lines to eight plies.

Selection ranks ordinary joint reach under the preliminary average strategy.
It has no deviation term. A uniform additive 1% floor preserves the ordering;
it can permit otherwise zero-score positions to fill remaining budget, but
does not reserve exploration coverage. Future allocation comparisons should
omit this floor; frozen existing policies retain their original identities.

## Distribution of extra edges

These percentages count allocated edges, **not game probabilities**.

| P1's opening category | Expanded positions | Extra edges | Share |
|---|---:|---:|---:|
| High card | 562 | 627,558 | 59.85% |
| Pair | 590 | 394,881 | 37.66% |
| Two pair | 133 | 25,189 | 2.40% |
| Trips | 11 | 946 | 0.09% |

| Claim category at the expanded ply-four position | Extra edges | Share |
|---|---:|---:|
| Pair | 191,867 | 18.30% |
| Two pair | 594,767 | 56.72% |
| Trips | 198,238 | 18.91% |
| Full house | 63,195 | 6.03% |
| Quads | 507 | 0.05% |

This audit does not yet measure final-policy reach or attacker reach through
these expansions. Counting allocated edges alone cannot establish good or bad
allocation.

## Cost variation

With `r` higher legal claims, an eligible two-ply expansion adds
`r * (r + 5) / 2` edges, including forced terminal calls. Summing this formula
over the saved expanded positions exactly reproduces the added-edge count.

| Cost statistic, across selected positions | Extra edges |
|---|---:|
| Minimum | 3 |
| 25th percentile | 168 |
| Median | 817 |
| 75th percentile | 1,272 |
| Maximum | 2,077 |

Costs are identical at positions with the same last claim, but differ across
claim levels. Full division by cost could over-favor cheap late positions.
Treat cost as a secondary experiment: first compare ordinary reach against
deviation reach at the same edge budget; consider a mild bounded penalty only
afterwards. Terminal/unexpandable positions already fail the `cost > 0`
eligibility check, so a cost-based implementation need not divide by zero.

## Proposed deviation comparison — not launched

For a fixed provisional strategy pair, compare frontier reach under:

1. Both current strategies.
2. P1's unilateral best response against fixed P2.
3. P2's unilateral best response against fixed P1.

The best responses are computed within the existing tree with its explicit
CALL/M leaf game. They integrate the opponent's hidden hand before choosing
actions, and do not require new whole-game continuation rollouts. Each player
can condition only on its own hand and public history. Never replace both
players by their best responses simultaneously for this calculation.

An initial allocation split could reserve 50% of added edges for ordinary
reach, 25% for each unilateral response. Deduplicate expansions and reassign
unused quota. This is a proposed heuristic, not a guarantee. It changes the
tree selected for the subsequent two-player CFR solve, not the solve's
objective to exploiting a fixed opponent.

Important limits:

- A best response inside the approximate leaf game can miss weaknesses hidden
  by that approximation. Near equilibrium, tied or near-tied response paths
  can also make the allocation unstable.
- The older `RectEngine.frontier_scores` helper was designed around frozen
  HALF0 leaf estimates. It must not simply be enabled unchanged for the
  current explicit CALL/M regrets and gadget. Use consistent frontier response
  values and correct root reach, and validate both seats against small exact
  backups.
- Extra growth stages alone do not identify better branches. C5 is suggestive
  but its advantage over the matched two-stage candidate is not established.

Cheap initial comparison: ordinary reach versus the three-distribution split
at 32k and 128k added-edge budgets, holding leaves, update count, execution rule
and growth schedule fixed. Use actual 5v5 PBS positions for local screens;
only promote a convincing method to one full-opening challenger. A separate
schedule comparison can follow, without confounding the allocation test.

## Reproduction

- Audit: `scripts/analyze_pbs_c4_allocation.py` (CPU only).
- [Compact accounting data](../../data/pbs_c4_allocation_20261124.json).
- Current growth: `scripts/run_pbs_five_search.py`, `scripts/pbs_gsg_search.py`.
- [Five candidates](2026-11-24_03-35-00_five_frozen_matrix_search_candidates.md).
