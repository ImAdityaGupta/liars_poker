# PBS18: search depth and when to resolve again

## Question

The preceding [convergence audit](2026-11-03_15-49-25_pbs18_convergence_audit.md)
reached a very low exact gap with depth-six searches that retained the averaged
local policy until each search boundary. Does resolving after every action help
or hurt at the same search depth? How does hidden sampled-iterate deployment
compare? Depth four is the main comparison; depth six is a small-game reference.

The user also suspects depth six succeeds because it gets close to terminal
play. We measure how frequently the *first* search's nonterminal boundary is
reached, both in self-play and against each seat's full best response. This
does not measure how much the network influences off-path search decisions.

## Matched setup

- Ordinary 18 claims, four ranks, four suits, two cards per player; not 18e.
- Same frozen value model throughout: `capacity_rich/model.pt` from the audit.
- Depths four and six; 256 alternating CFR+ updates per local solve.
- Linear strategy averaging; explicit 0.01% uniform action mixture defines
  off-path beliefs in every variant and is included in evaluation.
- At most four remaining higher claims: search through to terminal outcomes.
- `block_average`: keep the local averaged strategy throughout its searched
  block, then resolve using the hand weights that strategy induces.
- `receding_average`: same local search, retain only its first action's policy,
  propagate hand weights, and resolve again after every action.
- `block_sample`: privately sample a CFR iterate with probability proportional
  to its iteration number; retain its strategy and belief evolution through the
  block. Terminal-only subgames use their local average. Evaluate populations
  of 8, 16, 32 and 64 private seeds, eight seeds per GPU batch.
- Convert seed populations to realization-equivalent behavioral policies using
  *own* reach, independently for each player; never reveal the seed to BR.
- Full-tree exact best responses, not D1 or sampled matches. Gap is
  `100% - defender P1 win% - defender P2 win%`. Finite seed populations are
  distinct deployed policies; their differences are not Monte Carlo game CIs.

## Implementation and checks

Extended `block_policy` with an explicit replan interval, preserving the default
block behavior. Receding search uses the same solver and belief propagation.
The compute batch is bounded by 150,000 local public nodes to avoid allocating
large deep-search workspaces; batching does not truncate search or beliefs.

Seven mapping/hidden-mixture tests passed on the VM before launch, including
agreement with the previous receding implementation and preservation of the
opening solution. Separate CPU/FP64 full-BR verification is scheduled for all
four requested receding/sampled outcomes.

## Run and results

Started 3 November 2026, 17:59:59 UTC, on the idle PBS VM58333403.
The 5v5 GPU and its training are unchanged. No new training or teacher labels.

Completed comparison; all four new receding/sampled policies independently
verified with CPU/FP64 full best responses. Maximum discrepancy from GPU scores
is below 0.00001 percentage points; no invalid policy rows.

| Deployment | Depth 4 gap | Depth 6 gap |
|---|---:|---:|
| Average, retain block | 2.20592% | 0.06559% |
| Average, resolve every action | 17.68634% | 11.72063% |
| Hidden sampled block, 64 seeds | 1.36958% | 0.18583% |

![Search deployment, seed sensitivity, and neural-boundary reach](../../figures/pbs18_deployment_comparison_20261103.png)

[Raw scores, independent checks and coverage](../../data/pbs18_deployment_comparison_20261103.json).

The depth-four hidden mixture improves from 2.33071% (8 seeds), 2.63572%
(16), 1.84212% (32) to 1.36958% (64). Depth-six values are 0.14721%,
0.13159%, 0.14649% and 0.18583%. Finite-population effects are real; do not
present any of these populations as the infinite-randomness policy or infer
monotonic improvement from adding seeds.

Whole-policy construction/evaluation took 26s/116s/569s for the three depth-four
variants, and 17s/136s/401s at depth six. The sampled variants construct 64
complete seed policies; these are **not** per-decision online latencies.

The averaged depth-six policy reaches its first nonterminal neural boundary in
only **0.005815%** of self-play games, **0%** against the measured P1 BR and
**0.017224%** against the measured P2 BR. At depth four those numbers are
**10.907%**, **16.563%**, and **20.418%**. This supports the user's suspicion
that depth-six success relies heavily on explicit terminal outcomes in this
small game. Values on unvisited alternatives can still influence early play.

Remote artifacts:
`artifacts/pbs18_20261103/deployment_comparison/`.

Reproduce:

```bash
bash scripts/start_pbs18_deployment_comparison.sh
```

## Why the receding result requires investigation

The current receding variant is **unguarded**. It recomputes an equilibrium of a
local game under the ranges implied by previous assumed play. It does not carry
opponent counterfactual-value promises from the previous solve, and does not use
ReBeL's hidden sampled-iterate handoff. A local solver can trade performance
between opponent hands according to those assumed ranges; a full-game attacker
can change which hands reach the history. Solving each new local game well is
therefore not by itself a guarantee of a good full-game policy.

There are also empirical approximation questions: moving the horizon changes
which consequences are explicit and which come from the network, while replacing
an interior strategy can destroy coordination with previous choices. These are
hypotheses about the observed magnitude, not yet established causal attribution.

Completed checks:

1. Independent CPU/FP64 full BR of the complete saved policies.
2. Whole-game reconstruction with the original, separate receding implementation.
3. Replace one action-depth slice at a time in the frozen block policy, to locate
   which changes are most harmful (attribution hybrids, not fresh solves).
4. Resolve every action while keeping the original block's leaf boundary fixed,
   isolating horizon extension from replacing the previously computed strategy.
5. Inspect the full BR's opening choices and conditional values by private hand.

ReBeL explicitly gives an example where passing an almost-equilibrium average
range into a new best-response solve produces an exploitable pure strategy even
with a perfect value function. Its safe construction samples an iterate and
uses the associated belief evolution. This is a relevant mechanism, not proof
that it explains every point of our measured regression.
[Paper, section 6](https://arxiv.org/html/2007.13544v2#S6).
The released code has separate per-action and to-leaf recursion paths; the latter
copies the interior policy and propagates beliefs before resolving at leaves.
[Reference implementation](https://github.com/facebookresearch/rebel/blob/main/csrc/liars_dice/recursive_solving.cc).

### Diagnosis results

- Independent NumPy/FP64 evaluation confirms both large receding gaps.
- The original separate receding constructor gives **17.6863365%** at depth four,
  versus 17.6863403% for the new constructor. Maximum probability difference is
  **5.36e-7**. The opening policy is unchanged between block and receding variants.
- Nine tests passed, including policy mapping, hidden-mixture construction,
  bootstrap root-target accounting, and target zero-sum/bounds checks.
- Holding the search boundary fixed still gives **18.92216%** at depth four and
  **11.34474%** at depth six. Moving the horizon is not the sole cause.

Replace only the indicated action-depth slice in the block policy with the
receding policy's corresponding slice:

| Replaced decisions | Depth 4 resulting gap | Depth 6 resulting gap |
|---|---:|---:|
| None (block policy) | 2.20592% | 0.06559% |
| P2 first decision (action 2) | 7.89406% | 4.15702% |
| P1 second decision (action 3) | 4.62929% | 5.29276% |
| P2 second decision (action 4) | 9.48282% | 5.43687% |
| P1 third decision (action 5) | 8.44640% | 2.61166% |
| P2 third decision (action 6) | 2.27997% | 0.45258% |
| P1 fourth decision (action 7) | 2.21540% | 0.06902% |

These are fixed attribution hybrids, not a sum-of-effects decomposition and not
fresh searches with consistent ranges. Nonetheless, the harmful replacements
are clearly concentrated in early decisions rather than negligible late tails.
[Full diagnosis data](../../data/pbs18_replanning_diagnosis_20261103.json).

### The methodological problem, concretely

A local solve is allowed to optimize against its *assumed* opponent range. In a
whole-game best response, the opponent can change earlier actions and therefore
change the distribution of hands arriving at that history. Our receding variant
does not preserve counterfactual-value constraints from its parent solve. It is
not entitled to assume a new equilibrium against its chosen range is a safe
replacement for the old continuation.

A simple illustration is ordinary rock-paper-scissors. If a fixed opponent
distribution is `(1/3 + epsilon, 1/3, 1/3 - epsilon)`, its unique best response is
pure Paper. The assumed distribution is arbitrarily close to equilibrium, yet
an opponent who knows the resulting pure policy can switch to Scissors. This
illustrates why solving accurately against a nearly correct assumed range can
still yield a very exploitable policy. It is not a quantitative model of our
18-claim regression.

The code/evaluator checks found no implementation error explaining the result.
The methodological fix adopted for the next experiment is to **retain the local
strategy throughout its searched block**, with hidden sampled-iterate deployment
evaluated separately. Do not describe per-action average replanning as safe
ReBeL search. A future per-action method needs an appropriate safe handoff (or
must be explicitly treated as an unsafe heuristic); merely increasing its CFR
budget or extending its horizon does not supply one. The present evidence does
not separate every contribution from network errors, finite CFR budgets and
unsafe range conditioning, and does not establish a theorem for averaged blocks.

## Scaling discussion (not launched)

The next missing component is inexpensive training targets. The previous audit
used terminal subgame solves to label early beliefs. Its success is not yet a
demonstration of bootstrapped value learning. A useful next experiment would
freeze the current network for target generation, solve bounded local trees at
sampled beliefs, and train a new network on the resulting root value vectors.
Retain replay and cheap exact late-position labels. Compare actual deployed
policies with full BR at 18 claims after each round; do not choose a model only
by training loss or prediction agreement with its predecessor.

The historical 30-claim spec has five ranks, four suits, three cards per player,
and rank-high/pair/two-pair/trips/quads claims, giving 35 private hand types.
It would be the next scaling test after choosing a policy handoff and checking
bootstrapping. Use batched on-demand local solves and sampled whole-game
evaluation against fresh attackers; do not materialize its full public tree.
The old 30-claim policy is an available reference, not a PBS value network and
not an equilibrium teacher. No 30-claim job was started: the user clarified
that this is discussion while both requested 18-claim comparisons continue.
