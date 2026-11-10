# ReBeL for Showdown: design and staged plan

**Status: proposal (3 November 2026; Claude), for Codex review.** Nothing here has been run.

**Companion pages:**
- [visual explainer](https://claude.ai/artifact/BhQRGCRHBdsxAXcw5sCgHk) (private; real 2v2 numbers and a mini game solved live);
- [scaling review and late-claim restriction](2026-11-03_02-10-51_scaling_review_and_late_claim_restriction.md);
- [first belief-search pilot](2026-11-02_02-47-38_belief_search_value_pilot.md).

## Goal

Replace "a stored policy for every information set" with "search at every decision, with a learned value function at the search's edges". The motivation is the scaling review:
- The current recipe's direct-D1 gap roughly doubles per extra card from about seven cards in play.
- Progress per update is slowing.
- Its tabular prefix cannot reach 13 ranks.

ReBeL's network only has to cover the beliefs that good play produces. It does not have to cover every (hand, history).

The plan below adds one source of error at a time. Each stage is checked against an exact or well-understood answer before the next begins.

## What the first pilot established, and what this plan changes

The 2v5 pilot showed that whole-game repeated search with a neural boundary runs at modest cost, and that its arithmetic passes exact-oracle tests. Its policy lost badly to D1: P1 8.5% and P2 44.1%, against the source policy's 34.7% and 67.6%. It could not show *why*, because several known problems were present at once:

| Pilot choice | Change in this plan |
| --- | --- |
| Started at 2v5, with no exact reference | Start at the 18-claim game (exact solution and exact BR exist), then six-rank 2v2/2v3/3v2 |
| V seeded from frozen hybrid-policy rollouts | No seeding from policy values in the small games; V comes from search targets only. Seeding is optional later and kept separate. |
| About 5 minutes of training from 256 starting positions | Train until value error at queried positions stops improving; measure that error directly |
| 16 CFR updates per search | Sweep the iteration count with an exact leaf oracle first |
| Averaged-strategy handoff between searches | Sampled-iteration play, as in ReBeL; keep averaged handoff as a comparison arm |
| Value network input included the public history | Input is last claim + actor + beliefs only (see below) |
| 64-game evaluation | Exact exploitability (18-claim) or exact D1 (six-rank, small splits) |

## Formulation for this game

### The public belief state

- **The future of a round depends only on the last claim, who acts, and both players' beliefs.** Claims strictly increase and are public, so a history reaches the rest of the game only through the beliefs it produced.
- **The state is therefore** (last claim, actor, β₁, β₂). In multi-allocation work it also carries the hand sizes (n₁, n₂).
- **The history is not an input.** Two histories that produce the same beliefs are the same state.
- **β_i** is a probability vector over player i's possible hands: the deal prior times player i's reach, normalized.
- **Card removal enters through the deal kernel** K[h₁, h₂] = P(deal h₁, h₂), as in the existing code (`adjustment_factor`, the `Game.deal` matrix in `scripts/showdown_policy_tools.py`). Never treat β₁ and β₂ as independent.

### Values

- **What V outputs.** For each hand of each player, the conditional win probability if both sides play the rest of the round in equilibrium for these beliefs.
- **Counterfactual values** for CFR are recovered by multiplying by the opponent-reach-weighted kernel mass, Σ_o K[h, o] r_opp(o).
- **Constant-sum consistency.** Σ over the joint, weighted by K ⊙ (r₁ r₂ᵀ), of P1's win plus P2's win must equal 1. Enforce this by projection (as the pilot's corrected run does) and also add it as a loss term. Log the violation on every batch.
- **Calling never needs V.** Its value for each hand is exactly P(claim false | belief). Forced calls at the top claim are exact too. Give V the exact current-claim truth probability per hand as an input feature (the pilot did). It is cheap, and it is the single most informative quantity.
- **Hands with zero belief mass have undefined values.** Weight the loss by belief mass, or by mass plus a small floor, and keep exploration so off-path hands get some coverage.

### Search

- **Subgame.** From the current state, the actor's decision plus the opponent's reply (depth two in claims), with CALL exact everywhere and V at the remaining leaves. Depth one (actor only) is the cheaper baseline arm.
- **Solver.** CFR+ or DCFR over the subgame for all hands at once. At every iteration, recompute each leaf's beliefs from the current strategy and re-query V. This is CFR-D with a learned boundary. Leaf queries are batched per iteration.
- **Restricting claims inside the subgame (optional, later stages).** Full legal claims at the subgame root; a small public candidate set at deeper subgame nodes (the R1/R2/R3 sets in the scaling review). The opponent's actual claims in play are never restricted.
- **Warm start (optional).** An existing policy network can initialize the subgame strategy. Record whether it was used; it must not change the fixed point.

### Acting and moving to the next state

- **ReBeL's procedure:** sample one CFR iteration t (weighted to match the averaging scheme), sample the actor's move from σ_t, and update the belief about the actor's hand with σ_t: β′(h) ∝ β(h)·σ_t(move | h). The other belief is unchanged. At the search root, the move frequencies over random t equal the averaged strategy. Only the belief passed forward differs: each iteration valued its leaves under β·σ_t, and the averaged belief β·σ̄ was never queried. This is what ReBeL's guarantee relies on. Against a human, the bot updates its belief about the human's hand the same way, by running the search it would have run at the human's decision and sampling an iteration. Averaged handoff has no such guarantee, but keep it as a comparison arm because it is simpler to evaluate (next point).
- **Open question: evaluating sampled-iteration play.**
  - With averaged handoff, the search defines a fixed history-based policy. It can be tabulated over all public histories (262,144 in the 18-claim game) and attacked exactly.
  - With sampled-iteration play, the beliefs carried forward depend on random draws. The overall strategy is a mixture over those draws, and its exact best response is harder.
  - Options:
    - (a) estimate exploitability by sampling many seeds, each giving one deterministic policy that can be tabulated and attacked exactly, and report the spread;
    - (b) use the expected policy per public history as an approximation;
    - (c) check the ReBeL paper's own Liar's Dice evaluation method before choosing.
  - Report which definition each number uses.

### Training V

1. **Generate positions by self-play** with search, with ε-exploration (uniform legal action, with beliefs updated consistently) so V sees beliefs slightly off the usual path.
2. **At each visited state,** the subgame solve's root values (from the averaged strategy) become training targets for V at that state.
3. **Store** (state, targets, belief masses) in a replay buffer. Retrain V periodically, with value error on a held-out set of states drawn from the *current* search's play.
4. **Track how many states come from each claim level.** Coverage, not training time, is the expected bottleneck.

Training strictly top-down from the highest claim is not a substitute. The beliefs that occur at high claims depend on how play reached them, and the number of routes is far too large to cover in order. Positions near the top still give cheap exact targets, because forced calls are exact there.

### Network

- **Input:**
  - last claim, one-hot (K slots);
  - actor;
  - β₁ and β₂ (normalized; also try square-root scaling);
  - the exact truth probability of the last claim per hand for each player;
  - the hand sizes, when one network covers several allocations.
- **Output:** a value per hand for each player, sigmoid or clipped to [0, 1].
- **Loss:** belief-mass-weighted MSE or Huber, plus the constant-sum term.
- **Sizes:**

| Game | Hands per player | Claims | Input | Output |
| --- | ---: | ---: | ---: | ---: |
| 18-claim (4 ranks, 2v2) | 10 | 18 | ≈ 60 | 20 |
| Six ranks, 2v2 | 21 | 39 legal | ≈ 125 | 42 |
| Six ranks, 5v5 | 246 | 69 | ≈ 1,060 | 492 |
| Thirteen ranks, 5v5, no flushes | 6,175 | ≈ 296 | ≈ 25,000 | 12,350 |

Input counts include the per-hand truth features. Even the full game is a modest MLP; generating data is the cost.

## Staged plan and acceptance checks

### Stage 1: 18-claim game, exact leaf values

**Setup:**
- Spec: 4 ranks, 4 suits, two cards each, high card/pair/two pair/trips.
- The leaf oracle solves the leaf's subgame exactly from its beliefs. Dense tools exist: `liars_poker/algo/cfr_plus_dense.py`, `resolve_dense.py`, and `best_response_dense`.
- The search policy is tabulated with averaged handoff first, then with sampled-iteration play.

**Measure:** exact exploitability against the subgame depth (one or two claims) and the number of search iterations (16, 64, 256, 1,024).

**Accept when** the search reaches the dense CFR+ solution's exploitability to within a small margin, or the reason it cannot is understood. For example, averaged handoff may plateau when sampled-iteration play does not. The solved CFR+ reference and the existing neural 18-claim results (0.000708 for O_inverse_P + adaptive at 17,500) give the scale.

**Why first:** this separates search and handoff errors from learning errors entirely.

### Stage 2: 18-claim game, learned V

**Setup:** the stage-1 search with V trained by self-play as above. Use no policy-value seeding.

**Measure:**
- value error at the states search actually queries, against the exact oracle;
- exact exploitability as training proceeds;
- coverage by claim level.

**Accept when** exploitability approaches stage 1's level for the same search settings, and value error explains the remaining gap.

### Stage 3: six-rank 2v2, 2v3 and 3v2

**References:**
- 2v2 neural policy: tracker direct-D1 gap 0.64%; exact D1 0.54% (floor 10⁻⁵) and 0.17% (floor 0.1%).
- 2v3: 0.17%; 3v2: 0.06%.

**Measure:**
- **Exact D1** via `LimitedBestResponse`. It accepts any object with `spec` and `probabilities_for_hid(hid)`, so a tabulated search policy plugs in directly. See `scripts/showdown_pseudo_2v2.py`.
- **Behaviour** against the [2v2 policy analysis](../../policy_analysis/showdown_2v2_o4_4250.md).
- **Head-to-head** exact play against the trained policies, using `scripts/showdown_policy_tools.py`.

**Accept when** the D1 gap is at or below the trained policies' gaps, at a training cost we can state.

### Stage 4: 3v3 and up

**Measure:** tensor D1 plus the optimized-start attack, since search may move exploits earlier in the round. Introduce candidate-set restriction inside the subgame here and measure what it costs.

**Compare with** the current hybrid at each allocation, against the cost to reach a given gap.

### Stage 5 (later): one network across allocations

Add the hand sizes as inputs, and test whether training on several allocations helps each one. Rounds in a Showdown match are independent games, so per-round values are all a match needs.

## Playing on the site

Search at every decision is too heavy for the browser. Two routes:
1. **A small search server.** Bluffy's moves come from an API. Latency per move is about one subgame solve.
2. **Distillation.** Train a policy network on the search's actions in self-play, AlphaZero-style, and ship that to the browser. It loses search's ability to correct itself in play, but keeps a policy trained against belief-aware values. Measure it with the same attacks as any other policy.

## Reuse and engineering notes

**Reuse:**
- `scripts/showdown_belief_search.py`: batched local CFR+, value network, zero-sum projection.
- `tests/test_showdown_belief_search.py`: seven core tests, including exact-oracle backups and asymmetric hand sizes.
- Remove the history input from `BeliefValue.features`, or keep it only as an ablation.

**Add tests for:**
- the sampled-iteration belief update (beliefs after an action must match σ_t, not the average);
- leaf belief recomputation per CFR iteration;
- constant-sum consistency of V's outputs on random beliefs.

**Determinism:** fix seeds for search and iteration sampling, so a tabulated search policy can be reproduced and attacked.

**Memory:** the laptop runs out of RAM when two heavy evaluations run in parallel. Run local stages one process at a time.

**Cost to track:** search time per state (CPU and GPU), leaf queries per search, and V training time, so later stages can be compared with the hybrid at equal compute.

## Questions for review

1. Does the existing pilot code already recompute leaf beliefs at every CFR iteration, or once per search?
2. Which existing dense module is the best base for the stage-1 exact leaf oracle: `resolve_dense.py` or a fresh subgame solve on `cfr_plus_dense.py`?
3. For evaluating sampled-iteration play, does the ReBeL paper's Liar's Dice exploitability use a method we can reproduce on the 18-claim game?
4. Is stage 1 small enough to run entirely on the laptop CPU? Stage 2 might need a GPU only for V training.
