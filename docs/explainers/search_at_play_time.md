# Search at play time: improving a trained policy while it plays

**Status: explainer (5 October 2026).** Nothing here is implemented. It describes how a trained Liar's Poker policy could be made stronger at decision time, the standard way to do it safely, and what it would mean for us. Related notes:
- [non-exact best responses](non_exact_best_response_methods.md): our evaluator already uses most of the machinery described here;
- the [30-claim first run](../experiments/30_claim/2026-10-03_05-12-43_30_claim_first_run.md).

## 1. What we do today

Training produces an **average policy network**. To play, we feed it our hand and the public claim history, and sample an action from its output. Whatever mistakes the network makes are baked in: it has no way to notice, at a particular decision, that a different action would do better.

Our own evaluation shows those mistakes are real. Against the selected 1,110-minute 30-claim policy, depth-2 search discovers about **0.01245** exploitability, while [exact best response](../experiments/30_claim/2026-10-09_00-00-00_30_claim_streaming_exact_br.md) finds **0.01720**. The depth-2 estimate is noisy and is not the policy's exact exploitability.

## 2. The basic idea

At each decision, before acting, **think a few moves ahead** using what we know:

- **The public state** (the claims so far) is known exactly.
- **Our own hand** is known.
- **The opponent's hand is hidden,** but we can compute a **belief** over it. Start from the deal probabilities given our cards (blockers included), then reweight by how likely the opponent's past claims were with each possible hand, under a model of how the opponent plays.

With a belief and a model of future play, we can look ahead: "if I claim X, the opponent replies with this distribution, then I…". The search's main job is to pick or adjust our action using this lookahead, instead of trusting the network's raw output.

**One action needs no lookahead: calling.** Its value is exact given the belief: the probability that the opponent's last claim is false. A searching player never makes a bad call by accident, and the network's raw output can.

## 3. The trap: do not just best-respond to your own model

The simplest search is the one our **evaluator** does. Assume the opponent plays exactly our trained policy σ, and choose the action that maximises our expected value against it. This is a **best response to σ**.

That is the right tool for *measuring* σ's weaknesses, but the wrong tool for *playing*.

- **It is deterministic and exploitative.** It picks a single best action wherever it can, and assumes the opponent will keep making σ's mistakes.
- **A real opponent need not play σ.** One that adapts to our search player can exploit its determinism. Strategies that win the most against a fixed model are generally very exploitable themselves.
- **In Liar's Poker specifically,** a pure "maximise against σ" player becomes predictable. Its claims reveal its hand, because it no longer mixes bluffs and honest claims in balanced proportions.

So the goal is not "best response to σ". It is **"a better approximation of equilibrium play in the part of the game we are in now"**.

## 4. The principled version: subgame re-solving

This is what Libratus, Pluribus, DeepStack, ReBeL and Student of Games do, in different forms.

1. **Build a public belief state.** At the current public history, take a probability distribution over **both** players' private hands, as the opponent would see it. That includes over *our own* hand: from the opponent's point of view we could hold anything consistent with our claims. Both distributions come from σ's past play, which is why they are called *ranges*.
2. **Set up a small subgame.** Take the game tree from this public state, limited to a few more claims (a depth limit).
3. **Put values at the depth limit.** At each leaf, we need the value of the rest of the game for every hand pair. Options:
   - σ's own continuation value (play σ from there on);
   - a learned **value network** that takes the public state and both ranges;
   - a few blueprint strategies, so the opponent can choose how to continue ("multi-valued states", Pluribus).
4. **Solve the subgame** with CFR for a few hundred iterations, both players, over all hands in the ranges. The result is a strategy for this part of the game that is closer to equilibrium than σ's.
5. **Play** the solved strategy for our actual hand. Then re-solve at the next decision, starting from the updated ranges.

**Why both ranges, and not just our hand?** Solving with our true hand alone would let the solution depend on information the opponent doesn't have, and that is exploitable. Solving for every hand we could hold keeps our strategy balanced: bluffs and honest claims in the right proportions.

**"Safe" re-solving** adds a constraint. For every opponent hand, its value in the subgame may not be pushed above what it could get against σ. With that, the re-solved strategy is provably **no more exploitable than σ**, and usually much less. (Burch et al. 2014; Moravčík et al. 2017; Brown and Sandholm 2017.) Without the safety constraint, re-solving is usually better in practice but has no guarantee.

## 5. Why Liar's Poker is a good fit

- **All actions are public.** The public state is just the claim history: one integer bitmask.
- **The private state is tiny:** 10 hand types at 18 claims, 35 at 30, 126 at 69. Ranges are short vectors.
- **Subgames shrink fast.** Claims must increase, so after a few claims few higher ones remain. Late-game subgames can be solved almost exactly.
- **Terminal payoffs are cheap.** After a call, the outcome for every hand pair comes from the truth tables we already have.
- **We already have the machinery:** batched opponent-policy queries, exact beliefs with blockers, truth tables and depth-limited trees, all in [`br_limited_batched.py`](../../liars_poker/algo/br_limited_batched.py). Re-solving swaps the "maximise" step for a few hundred CFR iterations over both ranges.

## 6. What it would cost and what it would buy

| | Without search | With re-solving |
| --- | --- | --- |
| Per decision | One network forward pass (microseconds) | A subgame solve: milliseconds to seconds, depending on depth and the number of hands |
| Strength | Limited by the network's mistakes | Fixes local mistakes, especially calls. Usually a large gain in practice. |
| Training | Unchanged | Unchanged for a first version. A later version trains a value network for the leaves (ReBeL). |

The biggest practical question is **leaf values**. Using σ's continuation is cheap but inherits σ's mistakes beyond the horizon. A value network trained on public belief states (ReBeL's approach) is the principled answer, and it connects to the "better leaf values" discussion for our evaluator: both need the value of a state for each hand.

## 7. The catch: evaluating a search player

Our exploitability numbers are for a **fixed** policy. A search player's policy is defined implicitly: its action at a state is whatever the re-solve returns there. To measure its exploitability, a best responder must, at every state it explores, ask "what would the search player do here?", which means running a re-solve.

- **Exact evaluation at 18 claims is possible but expensive.** The dense evaluator would need the search player's strategy at all 2.6M information sets, which is one re-solve per public state with all hands at once. It might be affordable for shallow subgames.
- **Our sampled depth-2 responder works unchanged** in principle. It just queries the search player, a re-solve, instead of the network. The cost is the number of queried states times the re-solve cost.

In both cases, how the search player plays can depend on how play reached a state, through the ranges, so the evaluator has to pass that along consistently.

## 8. A sensible path

Now planned as two experiments:
- [18-claim search at play time](../experiments/18_claim/2026-10-05_04-00-00_18_claim_search_at_play_time.md);
- [30-claim search at play time](../experiments/30_claim/2026-10-05_04-00-01_30_claim_search_at_play_time.md).

1. **18 claims, no learning:**
   - search player = best 18-claim policy plus depth-limited **safe re-solving** with σ's continuation at the leaves;
   - measure exact exploitability of the search player (feasible at 18 claims), against the policy alone (0.00029).
2. **30 claims:** the same, initially measured with our depth-2 responder. The selected blueprint has 0.01720 exact exploitability but scores about 0.01245 against depth 2; any search improvement must be compared with the *same* evaluator, not against the exact score directly.
3. **Later:** a leaf value network (ReBeL-style), and using re-solving during training, as ReBeL does.

## References

- Burch, Johanson and Bowling (2014): *Solving Imperfect Information Games Using Decomposition* (safe re-solving).
- Moravčík et al. (2017): *DeepStack*.
- Brown and Sandholm (2017, 2019): *Safe and Nested Subgame Solving*; *Libratus*; *Pluribus*.
- Brown et al. (2020): *ReBeL: Combining Deep Reinforcement Learning and Search for Imperfect-Information Games*.
- Schmid et al. (2023): *Student of Games*.
