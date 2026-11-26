# What we learn in the continuation matrix M

23 November 2026. This explains the learned-matrix resolver used in the recent
SoG-inspired experiments, including the successful 256k-opening candidate.

## The short version

At the search frontier, the acting player gets two artificial planning actions:

1. **CALL:** receive the exactly known payoff for calling the latest claim.
2. **CONTINUE:** receive a payoff from a learned matrix M, indexed by both hands.

Both choices are part of CFR+, including its strategy average. In actual play,
CONTINUE is not a literal move: when play reaches that frontier, we search again.
Thus M approximates the value of future play; it does not prescribe that play.

We learn M indirectly from the per-hand values produced by larger searches.
We do not measure every entry by playing out that particular pair of hands.

## 1. What is stored?

There is one matrix per latest claim. For this symmetric 69-claim, 5v5 game:

| Object | Size | Meaning |
|---|---:|---|
| One M matrix | 246 × 246 | Actor's hand × other player's hand |
| All matrices | 69 × 246 × 246 = 4,175,604 entries | One continuation model shared across public histories |
| Exact CALL matrices C | Same shape | Determined by the game rules |

The hand indices represent rank-count hand types. Seats share an actor-relative
matrix: rows always refer to the player whose turn it is. We parameterize
M = C + correction. The successful projected fit keeps every payoff in [-1,1].
Impossible hand pairs receive zero deal weight and cannot affect predictions.

These are independent trainable table entries, not the outputs of an MLP. There
is no claim that the individual entries recover a uniquely determined true
continuation policy or a full-game equilibrium.

## 2. What does one training example contain?

A saved example has:

- the latest claim and whose turn it is;
- each player's reach-weight vector x and y;
- 246 target conditional values for P1;
- 246 target conditional values for P2.

The targets come from evaluating the same average policy of a larger local
search, for every private hand. That search itself eventually uses CALL/M at
its frontier. These are bootstrapped approximate search targets.

One PBS therefore supplies up to **492 target numbers**, rather than one game
outcome. The cycle21 fitting review used 47,201 saved PBS records across all
claims, before separating training and held-out histories: about 23.2 million
stored target numbers. They are correlated and are not independent observations
of 23.2 million matrix entries.

### Why 492 targets, rather than 246 squared?

There are246 possible private rank-count hands per player in this game. A
joint hand-pair table would indeed contain246 squared =60,516 slots before
excluding impossible pairs. The teacher currently returns **two conditional
value vectors**, not that joint table:

- P1's246 values answer: "For each possible hand I hold, what is my expected
  value against the opponent's conditional range?"
- P2's246 values answer the corresponding question from P2's perspective.

For example, temporarily ignore blockers and suppose a fixed searched strategy
has this P1 payoff matrix for just two hands per player:

| | P2 hand A | P2 hand B |
|---|---:|---:|
| P1 hand A | +0.8 | -0.4 |
| P1 hand B | -0.2 | +0.6 |

With uniform ranges, the teacher's P1 vector is `[+0.2,+0.2]` (row averages),
and its P2 vector is `[-0.3,-0.1]` (negative column averages). The full matrix
and the vectors describe different levels of information. In the real game
the averages use blocker-corrected conditional opponent ranges.

The search backs up these already-averaged per-hand quantities efficiently.
We could separately evaluate its fixed strategy for every hand pair, but that
is additional work, and those pair values would depend on the strategy found
for that particular PBS. They are not automatically a universal continuation
matrix for all ranges. The492 existing numbers are also not independent
constraints: their reach-weighted averages must agree with zero sum.

```mermaid
flowchart LR
    A[Current CALL/M model] --> B[Play and capture PBS inputs]
    B --> C[Larger local searches]
    C --> D[Two per-hand target vectors per PBS]
    D --> E[Fit the matrix entries]
    E --> A
```

## 3. How does a matrix predict values at a PBS?

Let $D(h,k)$ be the known deal weight, including card compatibility. Suppose the
actor holds $h$ and the other player's reach factor is $y$. Their conditional hand
distribution is

$$
P(k\mid h,\mathrm{PBS}) =
\frac{D(h,k)y(k)}{\sum_j D(h,j)y(j)}.
$$

The two action values for $h$ are

$$
q_M(h)=\sum_k P(k\mid h,\mathrm{PBS})M(h,k),\qquad
q_C(h)=\sum_k P(k\mid h,\mathrm{PBS})C(h,k).
$$

The fitting model chooses the larger value for each actor hand. The opponent's
value vector is then computed from those SAME hand-dependent choices and the
actor's reach weights. The two heads cannot independently invent incompatible
payoffs.

### A two-hand example

Ignore blockers just for this example. Let the opponent hold K1 with probability
0.8 and K2 with probability 0.2, and let the actor's two hands be equally likely.

| Actor hand | CALL vs K1 | CALL vs K2 | M vs K1 | M vs K2 | Expected CALL | Expected M | Choice |
|---|---:|---:|---:|---:|---:|---:|---|
| H1 | 1 | -1 | 0.8 | -0.4 | 0.60 | 0.56 | CALL |
| H2 | -1 | 1 | -0.2 | 0.6 | -0.60 | -0.04 | CONTINUE |

The actor's predicted vector is [0.60, -0.04]. The opponent's vector is
[-0.40, 0.20], using the actual choice made by each actor hand. Overall the
actor gets 0.28 and the opponent gets -0.28: the prediction is zero-sum.

Changing the opponent range can change which action H1 or H2 chooses, even
though the matrix entries stay fixed.

## 4. What optimization problem do we fit?

Let $F(M;\mathrm{PBS})$ denote the concatenated 492 predictions above. We minimize

$$
\frac{1}{N}\sum_{n,i}w_{n,i}\,
\operatorname{Huber}\big(F_i(M;\mathrm{PBS}_n)-v^{\mathrm{search}}_{n,i}\big)
+0.001\,\operatorname{mean}\big((M-C)^2\big).
$$

Hand weights are half uniform and half proportional to the blocker-corrected
posterior, with equal overall weight for the two seats. Adam uses learning rate
0.003 and batches of 128 PBS records, half fresh/refreshed and half replay.
The successful projected refit clamps M to [-1,1] after every optimizer step.

The CALL/CONTINUE choice makes this a piecewise problem. The code differentiates
through the selected payoffs, not through the discrete choice. Rows choosing
CALL can supply little or no gradient for M on that input.

In other words, we know one action's value exactly and learn a competing option
from **searched state values**. The labels describe the result of choosing
between the options; they do not separately label the losing option. M therefore
need not predict the state's value accurately when CALL is the better choice.

**Fitting and deployment have different roles:** fitting evaluates the little
CALL/M game's best choice at a supplied PBS. During the actual larger search,
the frontier choices have explicit CFR regrets and a reach-weighted strategy
average. Inspection uses that average; it does not replace it with a newly
greedy choice against the averaged beliefs.

## 5. Are there enough data to identify every matrix entry?

Not necessarily. A PBS constrains weighted row and column averages. It does not
tell us each pair's payoff separately.

For example, with uniform two-hand ranges, these different continuation matrices
have the same row means [0.2,0.2] and column means [0.3,0.1]:

$$
M_1=\begin{pmatrix}
0.8 & -0.4 \\
-0.2 & 0.6
\end{pmatrix},\qquad
M_2=\begin{pmatrix}
0.6 & -0.2 \\
0 & 0.4
\end{pmatrix}.
$$

Value targets at those ranges alone cannot distinguish them. Different ranges
add information, but similar ranges, unsupported hands and CALL-selected rows
leave ambiguity. Initialization, regularization and bounded payoffs help select
a useful fit; they do not prove identification.

This is also a model limitation: a fixed matrix plus one actor's choice cannot
represent every way that optimal future play reacts to both players' ranges.

### A concrete finding from the new audit

On the held-out cycle21 inputs, the learned continuation is strictly preferred
to CALL on about **29.4% of posterior actor-hand mass**. On the remaining mass,
the CALL action supplies the predicted actor value. The fitting objective does
not require the unused M branch to match that value.

Indeed, on the same actor-head targets and posterior weights, M by itself has
RMSE **1.159**, whereas the CALL/M model has RMSE **0.213**. On the hand mass where
M is not selected, M's error is **1.379**. Removing CALL exposes parts of M that
were never required to work as standalone value predictions.

A separate 32,000-update fit without the CALL choice reaches combined-head
held-out RMSE **0.349**, compared with **0.230** for CALL/M. It still predicts
less than the known CALL payoff on **56.5%** of posterior actor-hand mass.
That is a concrete modeling limitation in this screen, not evidence that every
possible value model without an explicit CALL action must be bad.

## 6. Is the separate CALL action the main breakthrough?

It is a strong hypothesis, not a settled attribution. Three changes matter:

1. **A real CALL option.** Adding CALL as a baseline to a neural prediction does
   not make it an explicit action in the searched game.
2. **One coherent payoff game.** Both players' values and their response to
   changing ranges derive from the same matrix and choices.
3. **Correct continuation averaging.** CALL/CONTINUE behavior is averaged with
   its own reach, just like earlier decisions.

Earlier screens found poor play with plain learned matrices, much better play
with CALL/M, and further improvement with explicit continuation averaging. Some
comparisons also changed fitted weights, search budgets or evaluator numerics,
so they cannot assign a percentage of the gain to any one component.

Similar held-out prediction errors have produced very different policy scores.
The success therefore does not establish that M predicts all individual pair
values accurately. A plausible explanation is that the search benefits from a
bounded, internally consistent continuation game with an exact legal fallback.

## Sources and follow-up

### Which M is in the 25 November large-opening experiment?

The 4k and 8k policies both load exactly the same frozen file:
`artifacts/pbs_sog_learning_lab_20261121/matrix_fit_review_20261122/projected_payoff.pt`.
`scripts/run_pbs_five_search.py:setup` loads it, and the overnight manifest hashes
it. This is the cycle21 learned matrix followed by the **4,000-update projected
refit on saved data** described in the fitting review below. The overnight
opening CFR+ updates do **not** further train M or generate new training labels.

There are 4,175,604 float32 entries, about **15.93 MiB** for M itself. The large
search memory footprint comes from per-history, per-hand CFR state, not from
storing one M matrix for every history: only the latest claim indexes M.

One way to think of the distinction is:

1. A matrix entry assigns a payoff to CONTINUE for a specified pair of hands.
   It is a fitted parameter, not an independently measured rollout result.
2. At a particular PBS we average that row against the compatible opponent
   range. The acting player never sees the opponent's actual hand.
3. CALL competes with that expectation. The opponent's values use the same
   hand-dependent choices with opposite signs.
4. The larger CFR solve optimizes the resulting approximate game. At the real
   unexpanded frontier the committed policy searches again. It does not cash
   out M as a real payoff or execute an identified continuation strategy behind M.

For example, suppose a row has CALL payoffs `[+1,-1]` and M payoffs `[+0.8,-0.4]`
against two possible opponent hands, ignoring blockers just for illustration.
At opponent weights `[0.8,0.2]`, CALL gives +0.60 and M +0.56. At `[0.2,0.8]`,
CALL gives -0.60 and M -0.16. The preferred option changes even though the
entries of M do not. In deployment CFR averages the explicit leaf actions;
these greedy comparisons illustrate their values, not a replacement execution rule.

Thus the model does use ranges, but in a restricted way. For a given actor hand,
its continuation value is a fixed weighted average of that M row. It cannot
fully represent how future strategies adapt to both players' ranges. That and
the lack of a concrete policy realizing M are distinct from failure to converge
in the approximate search game.

- [Matrix prediction implementation](../../scripts/pbs_sog_matrix_value.py)
- [Explicit frontier CFR and averaging](../../scripts/pbs_sog_explicit_choice.py)
- [Fitting mismatch and projected-fit experiment](../experiments/showdown_rank6/2026-11-22_20-22-37_coherent_continuation_fitting_review.md)
- [Earlier learning and CALL/M comparisons](../experiments/showdown_rank6/2026-11-21_13-10-49_sog_small_learning_studies.md)
- [Matched hypothesis study and live findings](../experiments/showdown_rank6/2026-11-23_17-23-00_matrix_call_hypotheses.md)
