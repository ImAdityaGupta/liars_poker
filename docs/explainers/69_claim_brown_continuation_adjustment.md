# Brown's continuation adjustment, explained for our 69-claim game

Written 26 October 2026. This is an explanation and proposed V-series design, not a report of a completed experiment. The numerical examples below are invented for clarity.

## 1. The problem we are trying to address

Our M-series solver improves P1's first two decisions. After those decisions, P1 follows B. The opponent can choose among several frozen continuation policies, including responders trained to attack us.

Consequently, the opening solver is answering:

> Which early moves work best when my later play is B, and my opponent can attack that later play?

Suppose a long bidding sequence would be good with excellent later play, but B handles it badly. The opening solver can learn to avoid that sequence. This can be the correct decision for the policy we actually deploy, M+B. It does not establish that the sequence is intrinsically bad, or that avoiding it is how an equilibrium would play.

That is one plausible explanation for our changing opening behavior. We have not established it as the cause.

Brown, Sandholm and Amos discuss a related problem: an approximate blueprint can be exploited by generated continuation strategies, making a depth-limited solver overly conservative. They propose reducing a generated opponent strategy's leaf payoffs by its excess infoset value over the blueprint opponent. The same reduction applies to every hidden state in that infoset. See Section 4 of [*Depth-Limited Solving for Imperfect-Information Games*](https://papers.nips.cc/paper/2018/file/34306d99c63613fad5b2a140398c0420-Paper.pdf).

The rest of this note translates that adjustment into our setting and proposes implementation choices for us.

## 2. Where it would go in our solver

Consider a nonterminal public history:

```text
P1 opens c -> P2 raises r -> P1 raises a -> continuation boundary
```

These are three public actions, containing P1's first two decisions. A CALL before this boundary ends the game and has its actual terminal payoff.

At the boundary, our table contains values for:

```text
(c, r, a, P1 hand x, P2 hand y, opponent continuation option j)
```

The value describes P1 following B from here while P2 follows option j. For example:

- B: B against B.
- R: B against a frozen responder R.
- CALL: the result of P2 calling immediately, computed exactly.

P2 chooses a continuation option knowing `(c,r,a,y)`, but without seeing x. Therefore it must use the same choice distribution across the possible P1 hands at that infoset. It cannot pick a different option after secretly inspecting our hand.

**The adjustment changes the numbers handed to CFR+ at this boundary.** It does not run extra CFR+, retrain B, or change the actual responder's decisions.

## 3. A worked example with two possible P1 hands

Fix one public history and one P2 hand. Suppose the reference P1 policy reaches this history with two possible hands, equally likely.

All entries below are expressed as P1 win percentages for readability.

| P1's hidden hand | B continuation against B | B continuation against R |
| --- | ---: | ---: |
| x1 | 60% | 30% |
| x2 | 40% | 50% |
| **Average under the reference 50:50 range** | **50%** | **40%** |

R costs P1 ten percentage points on average. The full adjustment gives P1 ten percentage points back in **both rows of R's column**:

| P1's hidden hand | B against B, unchanged | Adjusted R value |
| --- | ---: | ---: |
| x1 | 60% | 40% |
| x2 | 40% | 60% |
| **Average under the reference 50:50 range** | **50%** | **50%** |

This says: when we keep the reference range, do not penalize entering this continuation merely because R exploits B better than B does.

It does **not** make R identical to B. R still gives very different values to the two hands.

### Can R still punish a change to our earlier play?

Yes. Suppose the early solver changes its decisions so that the same history now contains 80% x1 and 20% x2.

| Continuation option | Value under the new 80:20 range |
| --- | ---: |
| B | 0.8 × 60% + 0.2 × 40% = **56%** |
| Raw R | 0.8 × 30% + 0.2 × 50% = **34%** |
| Adjusted R | 0.8 × 40% + 0.2 × 60% = **44%** |

Even after adjustment, P2 can choose R and reduce our surrogate value from 56% to 44%. Changing our range still has consequences.

The adjustment removed the original ten-point average disadvantage. It preserved how the responder treats different hidden hands, so it can still expose a new imbalance.

**Crucially, the real win rate against R is still 34% in this example.** The 44% is a training value in a modified game. There is no actual ten-point refund during evaluation.

## 4. The formula, with signs made explicit

For one P2 infoset `I=(c,r,a,y)`, let:

- `q_ref(x|I)` be a fixed reference distribution over legal P1 hands.
- `V_B(x,I)` be P1's continuation value against B.
- `V_j(x,I)` be P1's continuation value against generated responder j.

Compute one scalar per infoset and responder:

```text
delta_j(I) = max(0, sum_x q_ref(x|I) * [V_B(x,I) - V_j(x,I)])
```

Then use:

```text
adjusted_V_j(x,I) = V_j(x,I) + lambda * delta_j(I)
```

| lambda | Interpretation |
| --- | --- |
| 0 | Original values; ordinary unadjusted solve. |
| 0.5 | Remove half the responder's average advantage at the reference range. |
| 1 | Remove the entire average advantage at that range. |

If j is already worse for P2 than B on this reference range, delta is zero. We do not strengthen it.

The paper writes this from **P2's** perspective, subtracting from P2's value. Our tables store **P1's** value, so we add the same amount. Keep the artificial game zero-sum: P2 gets the negative of the adjusted P1 utility.

Our actual table convention is win = +1, loss = -1. Consequently, ten percentage points of win probability correspond to **0.20 utility**, not 0.10 utility. Apply the formula consistently in the table's native units.

A shifted value can exceed the bounds of a real win probability. It is then a surrogate payoff, not a probability prediction. Silently clipping it would change the adjustment and its preserved differences across hands.

## 5. Which reference range would we use?

For an initial V experiment with B as the reference early policy:

```text
q_ref(x | c,r,a,y)
    proportional to
chance_weight(x,y) * B1(c | x) * B1(a | c,r,x)
```

Normalize over legal x for the fixed y. `chance_weight` includes hand multiplicities and card compatibility; it is not generally uniform over the 126 hand types.

P2's probability of choosing r, conditional on its own hand y and observed c, is a common factor across these x and cancels. This is the usual counterfactual-range construction; it also avoids treating P2's own rare action as evidence about P1's hidden hand.

The two P1 action probabilities are important: changing early play changes which hands arrive at the leaf.

**Freeze this reference when constructing the adjusted game.** CFR+ still uses the candidate strategy's changing reaches in its normal updates, but the calibration offsets stay fixed. Continually recalculating offsets against every candidate range would continually forgive advantages that arise from the candidate's new mistakes.

If the reference gives an infoset zero reach, the normalized range is undefined. An initial implementation should leave that infoset unadjusted. Tiny-reach cases also need care because the inferred range and Monte Carlo mean can be unstable. An explicitly chosen full-support reference is a possible separate variant, not something to silently substitute.

## 6. What remains exact, and what this does not guarantee

For our first proposed V comparison:

- Keep real terminal CALL payoffs exact, including an immediate-CALL continuation option.
- Keep the B continuation column unchanged.
- Apply the correction only to generated responder columns.
- If we include J, keep its treatment identical across comparison arms; initially leave it unadjusted.
- Use the same menu and solver budget when comparing adjustment strengths.

Leaving CALL unadjusted is an explicit design choice for us: known terminal outcomes remain real. It also means an exact-CALL option may still beat B at the reference range; we are not forcing every menu option to tie B.

This is distinct from a **root gadget**:

| Mechanism | Where it acts | Purpose |
| --- | --- | --- |
| Root gadget | Entry to a subgame | Gives the opponent an outside option tied to reference counterfactual values. Appropriate bounds and an accurate solve can protect against making the full policy more exploitable. |
| Continuation adjustment | Depth-limit leaves | Changes continuation payoffs to reduce conservatism caused by an imperfect reference continuation. |

For a V opening solve starting at the beginning of the game, there is no earlier prefix to protect with a root gadget. Applying this correction alone provides **no guarantee of improved real exploitability**. Combining it with a root gadget would also require reconsidering the safety argument, because the leaf payoffs no longer equal real continuation values.

In particular, if we still deploy B in the suffix, its vulnerabilities remain real. An adjustment can encourage early choices that would need a stronger suffix to work. This is the central experimental risk, not just Monte Carlo noise.

## 7. How we could test a V series cheaply

First, isolate the adjustment from menu expansion:

1. Select a retained M-series menu and its raw continuation tables.
2. Calculate reference ranges and offsets using B.
3. Solve identical early games with lambda = 0, 0.5, and 1.
4. Evaluate the resulting actual policies with unadjusted payoffs, including fresh responders and fixed B/J opponents.
5. Compare opening claims, game lengths, and later-decision reach as well as scores.

Reusing the raw tables is valid because the underlying continuations are still frozen P1-B against each frozen opponent option. Changing the early policy changes their reach weights, not the conditional values of those fixed continuations.

An old responder remains a valid frozen menu option. It does **not** become a fresh best response to the new V policy simply because we reuse its table.

If the first comparison is promising, a genuine V meta loop would be:

```text
solve adjusted early game -> freeze V_i + B
    -> generate fresh responder to the real V_i + B policy
    -> build its raw continuation column against P1-B
    -> add its fixed-reference adjustment
    -> solve again with the expanded menu
```

Every headline evaluation uses the real game. A higher adjusted CFR+ objective is not evidence of improved playing strength. Monte Carlo uncertainty in the calibration is another reason to evaluate independently; taking a positive part of a noisy mean can itself introduce optimistic adjustment.

## 8. Relationship to unrestricted hybrid CFR+

An unrestricted hybrid offers another route: allow both early tables and both neural suffixes to change together, with adequate sampled traversal coverage. Then an early line can become attractive because its later play actually improves.

The V proposal instead asks whether calibrating the early solver's view of a still-fixed suffix yields useful policies. Both are worthwhile hypotheses, but their mechanisms and failure modes differ.

For the existing neural traversal recipe and its exploration behavior, see [69-claim neural CFR+ recipe and lessons](69_claim_neural_cfr_plus_recipe_and_lessons.md).
