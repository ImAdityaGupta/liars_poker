# Research directions after GSG

## What the latest evidence establishes

GSG scored 50.91% balanced wins against hybrid152k, with a 95% sampling interval
of [50.16%, 51.65%]. Against frozen D1(N006), its P1 win rate was 49.40%, versus
about 37.98% for N006 in a separate evaluation. This is encouraging, but neither
comparison measures GSG's own exploitability. Establishing comparable own-D1
scores is the immediate priority.

## Ranked next investigations

### 1. Spend hand compression on deeper, complete solves

Removing very small modeled chance mass can shrink both private-hand axes,
making much deeper public trees affordable. Measure time and residual local
gap against retained joint mass, support sizes and remaining legal raises.
Choose a complete solve when it fits a compute budget and has useful accuracy;
do not automatically start one at the earliest history where it fits in memory.

Keep full external beliefs and a defined fallback for omitted hands. Small
discarded mass under a modeled PBS is not a global safety guarantee against a
deviating opponent. Test support floors/unions and stronger attacks separately.

### 2. Improve growing search at equal wall time

Current GSG starts with four full plies, adds complete two-ply subtrees using
reach and unilateral-deviation scores, and resets regrets before the final
solve. Candidates: retain regrets during growth; spend fewer updates selecting;
rank expected benefit per added edge; mix reach with an exploration allocation;
compare 4+6 growth with staged 2+4+6. Preserve all legal actions at included
decision nodes and whole-block commitment.

Computing deep values at every frontier merely to rank frontiers defeats the
purpose. Use a small diagnostic panel to learn which inexpensive quantities
predict actual improvement, then test that rule on different PBSs. Reach alone
misses threats; raw deviation mass can overvalue expensive, unhelpful branches.

### 3. Check continuation consistency

At encountered frontiers, compare the parent's leaf prediction with the value
of the actual child resolver, at the same incoming beliefs and with matched
sampling conventions. Locate sign errors, systematic optimism/pessimism and
policy changes introduced by the handoff. This is a diagnostic, not permission
to re-solve inside a committed block.

### 4. Learn corrections where search actually needs them

HALF0 is a useful cheap baseline. Learn residuals from strong searches at the
frontiers used by opening/middle-game searches, with representative ordinary
play and counterfactual coverage. Track teacher solve quality, data age,
own-hand-weighted error, and error on solver-selected actions. Better random
leaf RMSE alone has previously failed to predict playing strength.

Keep cheap labels and expensive refinements identifiable. Test whether more
data, stronger labels or fitting quality is the limiting factor before another
long run. Deterministic baselines, richer rank-count features and learned
residuals remain candidates; no new representation is established as best.

### 5. Stronger evaluation and attack construction

Use comparable own-D1, independent confirmation and construction-particle
sensitivity checks first. Then selective D2 or a policy-improving pure attacker
can spend extra search at decisions where D1's ranking is uncertain. Keep the
fixed-opponent matrix: it answers a different question and can reveal cyclic
strength. Control variates reduce scoring noise, not attacker bias.

### 6. Borrow specific Student of Games mechanisms

[Student of Games](https://arxiv.org/html/2112.03178v2) suggests combining growing
search, retained local solver state, exploration, learned proposals and queried
subgame supervision. Its safety construction also carries opponent values;
our GSG implementation does not thereby inherit its safety guarantees.
Implement one mechanism at a time with measured compute and policy effects.

### 7. Scaling toward 13 ranks, five cards each, with straights

Without flushes, rank-count private states still compress the deck substantially:
6,175 possible five-card rank-count hands at 13 ranks, with at most four of any
rank. The existing categories give 286 claims; adding ten conventional straights
would give 296, subject to the chosen straight rules. A full four-claim table
would then have 313,413,310 histories, versus 864,501 at 69 claims.

Priorities are sparse blocker contractions, compressed private support, shared
opening work, uneven public trees and learned continuations. The proposed sparse
compatibility transform can reduce arithmetic structurally, but end-to-end GPU
speedups still require measurement. Flushes remain a separate future extension.

## Deliberately deferred

- Replacing private-iterate block commitment with continual average-policy
  re-solving: belief updates and averaging do not generally commute.
- Uniform six-ply opening expansion without a measured memory/time budget.
- More rounds of the same learner solely because a GPU is available.
- Claiming safety from small omitted mass or a finite opponent menu.

## Where additional compute could accumulate useful work

There are three distinct places to retain progress: regrets within a growing
local tree; a carefully fingerprinted shared opening solve; and a value/proposal
model trained from improved searches. More independently restarted shallow
solves only compound through the third route. That helps explain why more
training rounds have not reliably produced stronger policies.

A history hash alone is insufficient for reusing later policies: incoming
beliefs and the frozen value model also matter. Cache exact identical inputs
first. Approximate PBS reuse is a new algorithm and needs a separate error test.
Likewise, retaining opening regrets after a value-network update is a warm start,
not evidence that the old objective remains valid.

## Additional inexpensive diagnostic candidates

| Candidate | What would make it useful? | Main pitfall |
|---|---|---|
| Hybrid proposal plus exploration for expansion | Better own-D1 score per second than reach/deviation | Freezing the hybrid's blind spots into search |
| Keep regrets when a GSG tree grows | Fewer final updates for the same local gap and policy strength | Incorrect averaging weights for newly added infosets |
| Per-frontier complete-solve budget | Replace an unreliable leaf model at modest total cost | Spending the whole budget on rare, expensive tails |
| HALF0 residual trained on strong frontier labels | Lower action-selection error and stronger independent play | Fitting noisy/self-inconsistent labels very well |
| Exact-call/zero-sum/output consistency audit | Catch physically impossible values before they steer search | Clipping a symptom while leaving bad targets unchanged |
| Production-budget numerical invariance | Stable decisions when query batching or tracing changes | Short smoke checks missing accumulated CFR-AVG sensitivity |
| Compression sensitivity under an own attacker | Similar strength at materially less search cost | Measuring omitted mass only under optimistic modeled ranges |
| Sparse blocker contractions | Lower end-to-end time at larger hand counts | An arithmetic-count saving becoming irregular GPU overhead |

## How tomorrow's own-D1 results would change priorities

- **GSG clearly improves both seats:** prioritize retaining useful growth work,
  better branch allocation and compressed complete tails. Cheap leaves plus
  search would have stronger evidence beyond a single frozen opponent.
- **GSG mainly repairs D1(N006), but its own D1 finds a similar weakness:**
  inspect that attack's early decisions and handoffs. More depth alone has not
  solved the underlying problem; target continuation inconsistency and range
  assumptions before scaling the same recipe.
- **A011 is substantially stronger than HALF0/GSG under comparable attacks:**
  learned continuations remain valuable despite their regression errors. Focus
  on stronger frontier supervision and action-sensitive fitting diagnostics.
- **All remain close with broad intervals:** finish precision/attacker-quality
  checks before treating the ordering as a research result. Eight past-state
  particles are an approximation even when current-block averaging is exact.

The overnight campaign is documented in
[Own-D1 campaign](2026-11-19_04-00-00_own_d1_search_policy_campaign.md).

The terminal-budget diagnostic is prepared in
`scripts/run_pbs_terminal_budget_20261119.py`, but automatic approval review
blocked launching it as deferred work. It is unrun and needs scope confirmation
before execution. The own-D1 queue remains the only active overnight workload.
