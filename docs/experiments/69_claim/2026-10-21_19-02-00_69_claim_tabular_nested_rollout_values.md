# 69 claims: tabular nested CFR+ with rollout leaf values

**Design correction, 21 October 2026.** At each sampled public root, solve the
local imperfect-information game tabularly with CFR+. A neural network, if used,
would estimate *continuation payoffs at the depth limit*, not P1's strategy.
The resulting strategy is a hand-indexed local table for that public root.
P22 opens and B supplies P1 play after the local cut. Outside solved roots,
the playable offline control uses B.

## First experiment: no value network

Start with selected high-reach and broadly spread first-response roots `(c,r)`.
At a root, include P1's response, P2's next call/raise, and P1's next response.
Calls receive exact terminal payoffs. After a continuing P1 raise at that second
response, use batched Monte Carlo rollouts with P1=B and P2 choosing a fixed
continuation option from a small menu. P2's menu choice is made per P2 hand and
public leaf history, never per P1 hand. Freeze the sampled leaf payoffs while
CFR+ solves that root; otherwise regret updates would chase a moving target.

Use common random numbers across actions/options where possible. Keep separate
rollout samples for a held-out value check, and allocate more samples to leaves
whose payoff uncertainty could change the selected action. Do not let the
resolver see the true P2 hand during play. At the root, hand-pair chance weights
include P22's probability of opening `c`; they do not assume a P2 hand range
from observing raise `r`. Terminal calls are exact, so only continuing leaves
need Monte Carlo estimates.

Compare an unguarded local solve with a root-gadget solve using B's P2-hand
reference values, estimated with the same continuation menu and payoff units.
The gadget's safety is approximate because both its reference and the leaf
values are sampled. Measure held-out guard gaps by P2 hand, plus whole-game
scores against fixed J/B and a fresh depth-one responder to the complete
composite policy. Use P22+B and the existing one-response resolver as controls.

The main cost pilot should measure one early, one common middle, and one late
root. Record distinct local infosets, sampled continuing leaves, rollout time,
CFR+ time, memory, and held-out value stability. Limit expansion only after
measuring this cost; early depth-two roots may be much larger than the current
one-response game. Begin with one resolve per game and B thereafter.

## When a value network would help

Only add a value model if direct rollouts dominate cost. Train it on independently
sampled rollout targets, conditioned on public leaf history, private hands and
continuation option. Use it as a prediction plus Monte Carlo correction, or
allocate fewer rollouts where its held-out error is small. Check each option
and action family separately. A pure predicted leaf table is risky: tabular
CFR+ can systematically exploit small model errors at rare leaves. The
no-network rollout experiment establishes both a performance baseline and
training data for any later model.

An offline collection of solved roots remains a coverage-limited policy. To
act at arbitrary unsolved roots, either solve on demand or add a separate
policy generalization method; a leaf-value network alone does not supply an
action strategy there.
