# Showdown: does the current recipe scale, and restricting late claims

**Status: review and proposal (3 November 2026; Claude).** Nothing here has been run
yet beyond the cited results. Written for review by the user and Codex.

## Question

The six-rank Showdown runs now cover all 16 allocations. Can the current recipe
reach the full game: 13 ranks, five cards each, straights and possibly flushes?
The recipe is tabular CFR+ for the first four public decisions, neural regret and
average networks after them, and meta loops for early play. If it can't, what should
change?

**Short answer:** probably not. The measured gap grows quickly with cards in play,
and training progress per update is slowing. The full game also makes the tabular
prefix and per-allocation training infeasible. Two directions look worth testing:

- **Restricting the claims considered at later decisions,** while keeping early play
  fully open. This note proposes cheap tests.
- **Search at play time with a learned belief-value function** (ReBeL-style).
  [Codex's 2v5 pilot](2026-11-02_02-47-38_belief_search_value_pilot.md) was negative,
  but it tested a large game with a few minutes of training. A staged version is
  discussed separately.

## Where the current recipe stands

Direct-D1 gaps from the [progress tracker](../../explainers/showdown_rank6_progress.md),
latest completed evaluations (1,048,576 games/seat unless noted):

| Cards in play | Allocation (updates) | Direct-D1 gap |
| ---: | --- | ---: |
| 4 | 2v2 (neural, 4,250) | 0.64% |
| 5 | 2v3 (15k), 3v2 (11.5k, 4M games) | 0.17%, 0.06% |
| 6 | 2v4 (14.5k), 3v3 (13.5k), 4v2 (13k) | 0.49%, 0.47%, 0.32% |
| 7 | 2v5 (25k), 3v4 (22.5k), 4v3 (34k), 5v2 (17k) | 1.03%, 0.50%, 0.49%, 0.37% |
| 8 | 3v5 (30.5k), 5v3 (31k) | 1.67%, 1.41% |
| 8 | 4v4 (stronger attack, not comparable) | 2.27% |
| 9 | 4v5 (36k), 5v4 (36k) | 4.52%, 4.04% |
| 10 | 5v5 (13k, still training) | 8.88% |

### Four reasons for doubt

**1. The gap grows quickly with cards in play.** From about seven cards upward it
roughly doubles per additional card. That is despite the larger games receiving more
updates.

**2. Progress per update is slowing.** Fitting gap ∝ updates^−α between two
publications of the same run:

| Run | Publications | Gap | α |
| --- | --- | --- | ---: |
| 5v4 | 16k → 36k | 5.66% → 4.04% | ≈ 0.41 |
| 4v5 | 16k → 36k | 5.64% → 4.52% | ≈ 0.27 |
| 5v5 | 11k → 13k | 9.62% → 8.88% | ≈ 0.48 (early, short window) |

Extrapolating those rates, reaching a 1% direct-D1 gap needs on the order of 10⁶
updates for 5v4 and 5v5, and roughly 10⁷ for 4v5. At the measured seconds per update,
that is weeks to months of a single GPU per allocation. Two-point fits are crude; the
point is the order of magnitude, not the exact figure.
Sources: [credit interruption review](2026-11-01_12-15-00_credit_interruption_review.md),
[recovery data](../../data/showdown_recovery_20261102.json),
[5v5 recipe](2026-11-01_17-08-00_5v5_fresh_hybrid.md).

**3. Refining early play has stopped paying.**
- In 4v4, rho07 minus rho06 is −0.002 points [−0.022, +0.019].
- In 2v5, the meta candidates move P1 from 33.55% to 33.60% against own D1, within
  sampling noise.

**4. Direct D1 is a weak attacker, and probably weaker in bigger games.**
- It plans one own decision ahead.
- In 4v4, optimizing the first two P1 decisions before D1 found another 0.58 points
  against the same P2 policy.
- The gaps at nine and ten cards are therefore probably understated, likely by more
  than in the small games.

### Why the full game is out of reach for this recipe

| | Six ranks, 5v5 | Thirteen ranks, 5v5, straights, no flushes |
| --- | ---: | ---: |
| Claims | 69 | ≈ 296 |
| Private hands per player (rank multisets) | 246 | 6,175 |
| Public histories within the first four claims | ≈ 9 × 10⁵ | ≈ 3 × 10⁸ |
| Information sets within the first four claims | ≈ 2 × 10⁸ | ≈ 2 × 10¹² |

Claims: high card, pair and trips are 13 each, two pair 78, full house 156, quads 13,
plus about ten straights. Histories are increasing claim sequences, so there are
C(claims, k) of length k.

- **The tabular prefix cannot be stored or visited adequately.** It already spans
  about 10⁸ information sets at six ranks.
- **The neural suffix carries more of the game as cards increase.** More claims are
  true, so rounds run longer, and the suffix conditions on the whole claim history.
  We have not measured how much 5v5 decision mass lies beyond the fourth decision;
  that is a cheap check (below).
- **Every allocation is a separate run.**
  - Gain-a-card from 2: 16 allocations.
  - Lose-a-card from 5: 25 allocations.
  - Flushes would make suits matter: hands become card sets, about 2.6 million
    per player before suit symmetry.

## Restricting the claims considered at later decisions

### The idea

Keep the full claim set where strategy is rich: the opening and the first replies.
At later decisions, let a player choose only from a small candidate set: CALL plus
a handful of raises. The opponent may still claim anything, and we must still
answer any claim.

### Why it might work

- **The 2v2 analysis points this way.**
  - Later raises there are almost always the cheapest claim made true by the
    raiser's cards plus the rank the opponent named, or the cheapest claim one card
    short of that.
  - From the third claim on, more than 80% of decisions are calls.
  - [2v2 policy analysis](../../policy_analysis/showdown_2v2_o4_4250.md).
- **Answering arbitrary claims stays easy.** The future of a round depends only on
  the last claim, who acts, and both players' beliefs. The history matters only
  through those beliefs. So an off-candidate claim needs no action translation.
  We answer the claim actually made; only our belief update about it is uncertain.
- **The branching cut is large.** Late decisions with 30–300 legal claims shrink to
  perhaps 6–12 candidates. Neural targets, the tree and evaluation all shrink with it.

### Where the restriction starts

Your view: early play needs the full claim set; later decisions are where
restriction is plausible. Two ways to define "later", worth comparing:

1. **By decision count.** Full claims for the first k public decisions, matching the
   tabular prefix (k = 2–4); restricted afterwards.
2. **By claim level.** Full claims while the last claim is low on the ladder
   (for example below two pair); restricted above it. This tracks the remaining
   room, which differs a lot between 2v2 and 5v5.

### Candidate sets to compare

All are **public**: they depend only on the public history, so every hand chooses
from the same set. That keeps tabular, dense and belief-based solvers simple. A
hand-dependent set would also be a valid policy class but complicates solving.

| Set | Contents |
| --- | --- |
| **R1: nearest** | CALL + the m cheapest legal claims (m = 4, 8, 12) |
| **R2: family steps** | CALL + the cheapest legal claim in each family + the m cheapest overall |
| **R3: named ranks** | CALL + claims using only ranks already named, up to two ranks being new + the m cheapest overall |

R3 is closest to what the 2v2 policy does. R1 is the simplest baseline.

### Tests, cheapest first

**Coverage of existing policies.** For each trained allocation, measure the
reach-weighted share of late-decision probability that falls outside each candidate
set.
- This needs no training.
- 2v2 can use exact self-play enumeration (`scripts/showdown_policy_tools.py`).
- Larger allocations can use sampled self-play games.

**Projection cost.** Project an existing policy onto the candidate set: zero
everything outside it at late decisions and renormalize. Then measure its direct-D1
gap.
- This is the same check as the trimming experiment in the 2v2 analysis. Removing
  sub-0.1% actions *lowered* 2v2's exact D1 gap from about 0.6% to 0.17%; removing
  real 1–20% mixes raised it.
- Exact for 2v2 locally; tensor D1 on a VM for larger allocations.
- Projection is a pessimistic estimate, because the policy was not trained to live
  inside the restriction.

**Solve inside the restriction on an exactly solvable game.** On the old 18-claim
game, where dense exact CFR+ and exact best response exist:
- solve the restricted game;
- measure exploitability against an unrestricted exact best response.

This isolates the restriction's cost from training noise.

**Train inside the restriction.** Only if the earlier tests are encouraging: rerun a
mid-sized allocation with the restriction from scratch and compare the gap at
matched wall-clock time. 3v3 (13.5k, 0.47%) or 3v5 (30.5k, 1.67%) are candidates.
Report direct D1 and a stronger attack, since the restriction could shift where
exploits live.

**Cheap check that informs both directions.** Measure what share of 5v5 self-play
decision mass lies beyond the fourth public decision, and the distribution of round
length per allocation.

### Risks

- **A restricted player can be exploited by claims it never uses.** Balance at
  late decisions may rely on occasional large jumps. The unrestricted best response
  in the tests above measures exactly this.
- **Projection and from-scratch training can disagree.** A positive projection result
  should be confirmed by a restricted solve.
- **Players' beliefs after off-candidate claims rest on very little.** Their quality
  then depends on how the networks generalize.

## Search at play time

This is the larger change, and most promising for the full game.
- At each decision, solve a small subgame from the current public state, with
  both players' beliefs.
- Leaves use a learned value of (last claim, actor, both belief vectors).
- Train the value function from the search's own results.
- The claim restriction above can be used inside that search, with full claims
  at its root.

Codex's 2v5 pilot established that this is computationally feasible. The learning
recipe failed there. It doesn't separate value error, short local solves, unsafe
handoff and bootstrap quality. A staged plan with exact checks at each step is being
discussed and will be written up separately.

## Requests for review

- Are the extrapolations in "Progress per update is slowing" reasonable, or do
  the training curves show a regime change I'm missing?
- Is a public candidate set compatible with the hybrid trainer's action masks and
  the tensor D1 evaluator, or does either assume the full legal set?
- Which allocations' policies are available locally, so coverage and projection
  tests avoid VM time?
