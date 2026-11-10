# ReBeL and our Bluff Poker implementation

**Status: 4 November 2026.** Architecture and evidence, not a new training run.

**9 November follow-up:** [Four-ply openings, changing beliefs and CFR-AVG](four_ply_beliefs_and_cfr_avg.html)
is a new offline interactive walkthrough of the current search conventions and
the proposed next run. The historical account below remains dated 4 November.

[Open the interactive visual](../figures/rebel_and_bluff_poker.html). Click any
box for its explanation. The visual works offline, with no server or libraries.

![ReBeL and our two current paths](../figures/rebel_and_bluff_poker.png)

## What the latest result establishes

The depth-two oracle experiment finished: **1.560928% exact full-BR gap at 256
opening updates**, independently verified using CPU/FP64. Earlier checkpoints
were 4.990739% at 32, 3.429657% at 64 and 2.368381% at 128. Construction took
37.65 minutes; 99.58% was spent supplying continuation values. See the
[experiment report](../experiments/showdown_rank6/2026-11-03_23-20-00_pbs18_depth2_matched_oracle.md).

This supports the premise that a shallow opening can improve when supplied with
accurate handwise continuation values. It does **not yet establish scaling**:
the oracle repeatedly solved terminal subgames covering almost the whole
18-claim game. The deployed tails were those solved terminal policies. They
were not repeated shallow neural solves.

My assessment: we have much of the local search machinery, but have not yet
demonstrated the reliable learning-and-deployment loop needed for larger games.
The central challenge is replacing the expensive oracle while retaining its
useful effect on the policy.

## A. ReBeL: three distinct operations

### Search

Start from a public belief state (PBS). Build a bounded public tree, with action
tables for private hands. Each solver iterate induces new beliefs at its leaves.
Terminal payoffs are exact; a network supplies nonterminal **hand-value vectors**.
Back up these values and update the local strategy. The paper permits multiple
equilibrium solvers; CFR+ versus Linear CFR alone does not explain our gap.
[Paper, sections 4–5](https://arxiv.org/html/2007.13544v2#S5).

### Learn

Store search-derived root hand values as targets. Sample the next leaf PBS from
an intermediate iterate, with exploration by one player during training. Continue
searching there and train the value network from replay. Policy learning for
search initialization is optional. This is a feedback loop: search produces
targets for the network that supplies later searches.
[Paper, section 5.2](https://arxiv.org/html/2007.13544v2#S5.SS2).

### Play

The released sampled-block evaluator privately selects a solver iterate,
retains its interior actions, propagates its corresponding beliefs, and searches
again at a nonterminal boundary. Its linear configuration weights the iterate
selection. It does not replace every interior action with an unrelated solve.
[Reference recursive code](https://github.com/facebookresearch/rebel/blob/main/csrc/liars_dice/recursive_solving.cc).

The paper's safety result concerns the specified randomized construction under
value-accuracy and solving assumptions, in expectation over private randomness.
It does not require a Brown-style root opt-out gadget.
[Paper, section 6](https://arxiv.org/html/2007.13544v2#S6).

## B. What our code actually implements

### What "averaging" means here

Our search generates a sequence of candidate strategies, not a sequence of
ever-better final answers. The local strategy accumulator uses iteration weight
times **own reach** times action probability. For a fixed hand and public
history I, it represents

\[
\bar\pi_i(a\mid I)=
\frac{\sum_t w_t\,r_i^t(I)\,\pi_i^t(a\mid I)}
     {\sum_t w_t\,r_i^t(I)}.
\]

For example, two equally weighted candidate policies reach a particular
infoset with own probabilities 0.9 and 0.1. The first always calls there, the
second never calls. The equivalent averaged policy calls **90%**, not 50%.
Privately selecting one complete candidate policy at the beginning gives the
same realization probabilities as this own-reach-weighted behavioral policy.
Selecting a fresh candidate independently at every node generally does not.

There is a second average in our learning code: average **root hand-value
vectors across search iterates**. This provides value-training targets, not
action probabilities. Each vector was computed using that iterate's leaf
beliefs and associated continuation values.

The subtle issue appears at a truncated boundary. A candidate opening and its
continuation belong together. Combining complete candidates is different from
averaging only the openings and then independently solving a new continuation
at the averaged beliefs. The latter is our averaged-block deployment variant;
it need not preserve the former's mixture or strategic behavior.

The sampled-block construction preserves the selected iterate's local policy
and belief handoff, then samples within a new solve at the next boundary. In
the reference linear configuration, later iterates receive more probability.
[Reference sampled evaluator](https://github.com/facebookresearch/rebel/blob/main/csrc/liars_dice/recursive_solving.cc).

Our latest oracle diagnostic instead explicitly combined **complete**
opening-plus-matching-tail policies, with own reach. It did not average the
opening and solve a new tail once at its averaged beliefs.

The visual's original phrase "Block mode works; deviations remain" was a status
description, not an algorithm. It has been replaced with **"Sampled or averaged
blocks: two tests"**. Both retain a block and resolve at boundaries; they differ
in which local strategy they retain. Our sampled implementation also uses the
previously documented terminal-average exception and action smoothing.

There are **two different paths**, which should not be conflated.

| Component | Our learned-value path | Latest oracle diagnostic |
|---|---|---|
| Root state | Last claim, actor, two hand-reach factors, correlated deal kernel | Same |
| Search | Local tabular alternating CFR+, tested at depths 2/4/6 | Depth-two opening CFR+ |
| Nonterminal leaves | Frozen PBS value network during each solve | Adaptive terminal CFR+ solves, local gap at most 0.02 percentage points |
| Beliefs | Recomputed from the current local strategy during search | Same |
| Learning | Supervised teacher fits, targeted refinement, and bounded bootstrap trials | No model fitting; saves queried values and measures existing network error |
| Deployment | Sampled blocks or averaged blocks; per-action replacement tested separately | Join each opening iterate to its matching terminal policies; exactly combine complete policies using own reach |
| Evaluation | Full tree materialized on 18 claims; finite hidden-seed mixtures where applicable | Full tree materialized; integrates every opening iterate, no seed sampling error |
| Scale limitation | Learning stability, branching and full-tree evaluator | Terminal oracle and full-tree construction |

### A concrete two-action local tree

For our current example, the local tree starts before P1's first claim:

```text
                       P1: choose first claim c
                         /       |       \
                       c=0      c=1      ...
                        |
                   P2: respond to c
                   /             \
                CALL           raise r > c
                 |                 |
            exact payoff      leaf PBS(c,r)
                              P1 to act next
                                   |
                      value provider returns two vectors:
                      v1[every P1 hand], v2[every P2 hand]
```

Depth two means **two public actions**, not two decisions by each player.
Every represented public node has a policy row for each possible hand. The
solver is not choosing actions while being told both players' actual hands.

The cadence for a repeated depth-two block resolver starting with P1 is:

```text
solve moves 1–2 → play P1 then P2 → solve moves 3–4 → play P1 then P2 → ...
```

So P1 gets a new solve at each of its turns. P2's response is inside the retained
block. With depth four, a block covers two decisions per player before the next
solve. The completed oracle diagnostic instead optimized moves 1–2 with full
terminal continuations and deployed their matching complete-policy mixture;
it did not use the repeated depth-two cadence after those opening moves.

For a fixed public leaf `(c,r)`, the values are queried again as the strategy
changes. They are not one permanently fixed table entry for that history.

### Exactly what our beliefs mean

Let `D[h1,h2]` be the joint deal probability, and `x[h1]`, `y[h2]` each player's
likelihood of taking their own preceding actions. Then

\[
\beta(h_1,h_2) = \frac{D(h_1,h_2)x(h_1)y(h_2)}{\sum_{i,j}D(i,j)x(i)y(j)}.
\]

If P1 chooses action `a`, update `x[h1] *= policy[a | h1]`; if P2 acts, update
`y` analogously. The kernel accounts for card removal. Even though only one
factor changes, **both posterior hand marginals can change** because deals are
correlated. These are beliefs induced by the search construction, not a claim
that an arbitrary opponent actually follows our modeled strategy.

Our 18-claim game has ten rank-multiset hands per player, so a leaf query returns
20 conditional values. For P1 hand `h`, the counterfactual backup multiplies
its value by `sum_j D[h,j] y[j]`. Own reach enters regret averaging separately.
This accounting, including values for zero-own-reach hands, is important.

Rank-count and pair/trips features can augment the full factors. Marginal
rank-count probabilities alone generally lose correlations between ranks and
are **not an equivalent replacement for the full hand distribution**.

### Where we are close, and where we differ

- **Local engine: close structurally.** We have handwise action tables, exact
  calls, changing leaf PBSs, value vectors, GPU backups and reach-aware mixtures.
- **Training: partial.** Our current strong models involved small-game teacher
  labels. Four subsequent bounded bootstrap rounds did not improve the selected
  incumbent. We have implemented pieces of a closed loop, not established
  sustained learning from bounded searches on larger games.
- **Deployment: a working block variant, with deviations.** The learned path
  adds 0.01% uniform action mass and uses an averaged policy when a local tree is
  terminal. Its sampled-iterate convention also differs from the reference.
  Per-action replacement performed poorly and is not our clean reference.
- **Solver: a choice to verify, not a presumed explanation.** Our CFR+ clips
  cumulative negative regret; the reference's Linear CFR discounts signed
  regret. Their iteration and initial-policy weighting also differ. The
  reference uses current strategies for both sampling and belief propagation.
  [Reference solver](https://github.com/facebookresearch/rebel/blob/main/csrc/liars_dice/subgame_solving.cc).
- **Evaluation: currently small-game machinery.** Enumerating every public
  history and integrating full policy populations is valuable for correctness
  checks but must not become a requirement for playing a larger game.

The [handoff audit](../experiments/showdown_rank6/2026-11-03_23-00-00_pbs18_rebel_handoff_code_audit.md)
records the code paths and tests. The
[bootstrap report](../experiments/showdown_rank6/2026-11-03_18-10-00_pbs18_bootstrapped_value_learning.md)
records the unsuccessful bounded learning rounds.

## C. What I would improve next

These are proposed steps, not additional jobs launched by this explainer.

### Depth and resolve frequency are separate choices

We have already tested repeated depth-two neural block construction. The earlier
round03 network, 64 local updates and 32 hidden seeds gave 12.5618% full-BR gap.
With averaged blocks and the rich frozen network, 256 updates gave 12.0557% at
depth two, 2.20592% at depth four and 0.0655863% at depth six. These averaged
results compare depths within that deployment variant; they are not a matched
sampled ReBeL comparison. See the
[convergence audit](../experiments/showdown_rank6/2026-11-03_15-49-25_pbs18_convergence_audit.md).

We have not completed the clean counterpart of the latest oracle diagnostic
that deploys sampled depth-two blocks repeatedly all the way through, under the
same teacher accuracy and policy conventions. That is distinct from the current
oracle's full terminal tails. A matched oracle-versus-network block test remains
useful; naive full-policy construction with an oracle at every boundary could
be expensive and should be budgeted first.

A retained block is a contingent strategy, not a fixed action sequence. In a
depth-four block, P1's second action depends on P2's observed response and P1's
hand. Beliefs can update after each observed action even when optimization is
deferred until the block boundary. Less frequent solving does not mean ignoring
new observations inside the searched tree.

Our interpretation of the depth tradeoff: deeper blocks can bring exact terminal
outcomes closer and reduce successive value approximations, but widen search
and change which beliefs query the network. At fixed compute, they can also
leave fewer solver updates or fewer training examples. Shallow blocks are
attractive when the value function is accurate enough. Neither more depth nor
more frequent replanning is an unconditional improvement with approximate values.

In the measured averaged depth-six policy, only 0.005815% of self-play games
reached the first nonterminal boundary. Its tiny gap therefore is weak evidence
for effective repeated neural solving in a larger game. Unreached alternatives
still matter for search, so this statistic does not make the network irrelevant.

### 1. Replace the oracle in a controlled way

Train on saved oracle-query PBSs, holding out entire trajectory/solve groups;
neighboring iterations are highly correlated. Then let the network drive a
depth-two opening solve, retaining accurate terminal deployment for this one
diagnostic. This separates value-prediction error from recursive deployment
error. New network-driven searches will visit new beliefs: label a bounded
sample of those requests too. A low held-out RMSE alone is insufficient;
measure the resulting policy's exact gap and wall time.

### 2. Close the learning loop using the same deployment contract

Use sampled-block searches to collect new root targets and subsequent PBSs,
with unilateral exploration and replay. Preserve the correspondence between
which iterate generated a belief and which policy is retained. Evaluate a
bounded snapshot periodically with full BR on 18 claims. The milestone is
several rounds that consistently improve a fixed-depth learned policy without
fresh expensive terminal labels at early states.

### 3. Scale the local work, not the materialized whole-game policy

Move to on-demand blocks on sampled trajectories. Batch independent searches
and all compatible leaf-network requests; keep exact terminal calls. Later
searches begin at the reached boundary PBS. For larger branching factors,
measure local-tree memory and work before choosing depth or public action
restriction. Action restriction is a separate approximation, so evaluations
must allow attackers to use omitted actions.

In a game with K increasing claims, a full two-raise opening has order K-squared
leaves; four raises have order K-to-the-fourth leaves. Even a perfect cheap
network does not eliminate the cost of enumerating an overly wide local tree.

### 4. Improve representation and initialization once the loop is measurable

Keep full hand factors; add useful deterministic features such as rank counts,
pair/trips probabilities and conditional claim truth. The current rich network
already includes conditional truth features for all claims, transformed range
inputs and actor symmetry. Test improvements by searched-policy quality, not
feature count alone. A learned policy initializer could reduce search updates,
but needs a consistent regret/average initialization method.

### Practical conclusion

The oracle curve makes this direction worth pursuing. The next decisive result
would be **similar useful policy improvement from inexpensive learned leaves,
followed by stable recursive block deployment**. A larger oracle run or a larger
network by itself would not establish that.

## Implementation map

| File | Role |
|---|---|
| [pbs18_core.py](../../scripts/pbs18_core.py) | Deal kernel, local trees, changing-belief backups, CFR+, full BR |
| [pbs18_value_v2.py](../../scripts/pbs18_value_v2.py) | Rich PBS feature network, two hand-value vectors |
| [pbs18_search_audit.py](../../scripts/pbs18_search_audit.py) | Block and per-action policy construction |
| [pbs18_hidden.py](../../scripts/pbs18_hidden.py) | Private-seed mixture using own reach |
| [run_pbs18_bootstrap.py](../../scripts/run_pbs18_bootstrap.py) | Bounded-search target collection and replay fitting |
| [pbs18_matched_oracle.py](../../scripts/pbs18_matched_oracle.py) | Accurate teacher values and matching terminal policies |
| [run_pbs18_depth2_oracle_benchmark.py](../../scripts/run_pbs18_depth2_oracle_benchmark.py) | Latest diagnostic and exact complete-policy mixture |
