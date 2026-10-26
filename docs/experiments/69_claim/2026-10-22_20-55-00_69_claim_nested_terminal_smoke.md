# Nested solving to terminal: first 69-claim smoke and cost boundary

**22 October 2026.** This is a deliberately narrow smoke of repeated P1
resolving after M08's two saved decisions. It tests the hand-reach handoff,
separate root-reference values, exact terminal calls, and where the naive
recursive continuation calculation becomes infeasible. It is **not** a playable
whole-game policy or an exploitability result.

## What the smoke actually does

[`smoke_cfr69_nested_tail.py`](../../../scripts/smoke_cfr69_nested_tail.py)
starts at a reachable P1 third-decision history. M08's matched opening and
first-response tables determine the P1 counterfactual hand-pair reach. Every
later P1 decision invokes local CFR+; there is no B or neural P1 action after
the start root. P1 or P2 calls are scored from the exact claim truth. The
restricted P2 menu at each P1 raise contains immediate Call, raise to the next
claim, and raise to the final claim. A raise to the next claim invokes the
same resolver at the next P1 decision. The script loads the B snapshot only
to obtain the 69-claim rules, private hands, and truth tensor; it never asks
that model for an action.

For this bootstrap experiment, the root gadget's reference policy is uniform
over legal P1 actions with half its mass on Call. Its opt-out values are
calculated **separately** by following that reference to terminal and letting
P2 choose its best restricted-menu action by public action and P2 hand. The
candidate's child values use nested CFR+ instead. This is a coherent toy
reference, but it is not the intended previous complete policy, and the small
P2 menu is not a whole-game safety certificate. Hypothetical child ranges in
the first pass use provisional parent rows; the root-refresh check below
recalculates them after solving the parent.

## Measurements on the 5090

The first three rows use the same M08 prefix `(10,11,26)`, changing only P2's
last claim. Times exclude model/game setup and include all descendant solves.

| P2's last claim | Nested P1 CFR+ resolves | Updates per resolve | Total | CFR+ | Other value/reference work |
|---:|---:|---:|---:|---:|---:|
| 62 | 8 | 100 | 1.37 s | 1.32 s | 0.05 s |
| 60 | 21 | 20 | 1.07 s | 0.93 s | 0.14 s |
| 56 | 144 | 20 | 5.20 s | 3.65 s | 1.54 s |

The expansion is roughly Fibonacci-like even with only the single-claim and
final-claim P2 raises. This exact recursion would make **2,584** P1 solves
from last claim 50, about **318,000** from 40, and about **39 million** from
30. Those are structural counts from the smoke's branching rule, not timed
runs. Earlier histories and a fuller P2 action set make exhaustive nested
continuation evaluation impossible. The viable algorithm must sample and
share complete trajectories, with a fixed compute budget; it cannot run this
recursive routine for every hypothetical leaf.

At last claim 62, allocating 100 CFR+ updates to the requested root but only
20 to each hypothetical descendant reduced runtime from **1.37 to 0.83 s**.
The root strategies differed by only `4.3e-7` in reach-weighted total
variation and at most `3.2e-5` for any P1 hand in this *restricted smoke*.
This is evidence for testing a much smaller descendant budget, not a general
claim that 20 updates always suffice: the root gadget's mean entry probability
here was almost zero, so its output is a weak policy-quality comparison.

When the first root policy was used to update P1's hand reach and the next
actual public history `(10,11,26,62,63,64)` was re-resolved, that P1 hand
range had total-variation distance **0.988** from the provisional range used
to value that branch. The second solve still produced valid action rows. A
second pass that refreshed the *first root's* child values changed the first
root policy by only **0.00096** reach-weighted total variation in this case.
The large child-range change is the warning: a local value table calculated
under provisional parent play is not generally self-consistent after the
parent strategy changes.

The checks in [`test_cfr69_nested_tail_smoke.py`](../../../tests/test_cfr69_nested_tail_smoke.py)
verify that child reach multiplies all P1 hand rows without P2 action reach,
that the resolver invokes later roots, that action rows normalize, and that
the final claim forces the exact call payoff. The GPU run JSON files and
compared root arrays are under `artifacts/cfr69_nested_tail_20261022/` on the
VM; the small metrics and root arrays for the compute-budget comparison have
been copied to the laptop. The VM remains running.

## Next viable continuation service

The first full-game prototype should hold a complete *previous policy
version* fixed as the reference, including its on-demand later resolver.
For a requested local leaf, sample a bounded number of complete trajectories
through that policy, invoking its resolver at later **visited** P1 decisions.
Group identical public histories and share their transient solves across
rollouts; discard those solves after the batch or game. Exact calls and a
short terminal tail need no sampling. This makes cost depend on the number
of sampled visited states rather than all legal descendant histories.

The local candidate can then spend more CFR+ updates at the actual decision
than at hypothetical descendant decisions. A useful first schedule to test is
100 updates at the requested root and 20 at visited descendants, while
reporting both value sampling and CFR+ time. The continuation sample should
also record how often a descendant resolve is repeated and how far its
hand reach moves when parent rows change. Candidate values require an
independent validation stream, and the root gadget's opt-out values must be
computed under the frozen previous policy rather than recycled from candidate
continuations. A later M08-style opening solve must refresh leaf estimates
after early tables change appreciably.
