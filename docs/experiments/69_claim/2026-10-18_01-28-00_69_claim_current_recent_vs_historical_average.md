# 69 claims: current and recent policies versus the historical average

## Question

The published O4 average is nearly flat near 0.09 depth-one CALL discovered exploitability. Is the regret network already producing better **current** policies, with O4 lagging because it fits a long historical strategy reservoir?

The previous O4 weight and optimizer sweeps refitted the same historical reservoir. They did not compare it with current policies or a recent-policy average.

## Method

Continue D8M from its iteration-43,392 rolling checkpoint, without changing its regret, Q, traversal, or strategy recipe. Export its regret-matched current policy at 43,392 and every 16 iterations through 43,520. This adds policy serialization, not optimizer work or O4 refits. At 43,520, compare three policies against the same depth-one CALL responder and indexed game streams:

| Candidate | Definition |
| --- | --- |
| H | The ordinary historical O4 policy published at 43,520 |
| C | The regret-matched current policy at 43,520 |
| R | Equal-prior, commit-once mixture of current policies at 43,392, 43,424, 43,456, 43,488 and 43,520 |

R is a five-snapshot approximation to a recent-window average, **not** the exact average of every intervening strategy. At a public history, the evaluator updates each mixture component's weight by the likelihood of that player's earlier actions under the component. It does not take a pointwise mean of action probabilities. The comparison measures each candidate against a separately adapting responder, not merely against a fixed opponent.

Use paired candidate-minus-H intervals from identical indexed deals and random streams. These intervals measure evaluation sampling uncertainty, not variation across training seeds. A depth-one CALL score remains a restricted-responder lower bound on exact exploitability.

## Interpretation planned before results

- If C is better but R is not, one good iterate does not establish that historical averaging is the bottleneck.
- If R is convincingly better than H, a recent or discounted published average merits a matched training follow-up.
- If R and H are similar, this one-window check does not support averaging history as a large lever; investigate sampled regret targets and fitting next.
- If both C and R are worse, historical averaging is currently helping rather than hiding superior recent play.

The H/C/R comparison does not test whether O4's neural fit is inaccurate. It changes the history being averaged and, for R, removes fit error; a large R advantage would need a second window or a fitted recent-average control before attributing the cause uniquely.

## Results

At the **start** of the window (43,392), the current policy scored 0.1334 versus 0.0836 for its same-iteration historical O4 policy over 10,000 paired games per seat. The current-minus-historical difference was **+0.0498**, 95% paired interval **[+0.0409, +0.0587]**. Thus the single start current iterate is clearly worse under this evaluator; historical averaging is helping at that point. This does not answer whether a mixture of several recent iterates can recover or exceed O4.

At **43,520**, all three candidates were scored on 10,000 paired games per seat:

| Candidate | Discovered exploitability | Paired difference from H (95% interval) |
| --- | ---: | ---: |
| H: historical O4 | 0.0842 | — |
| C: current policy | 0.1390 | +0.0549 [+0.0458, +0.0639] |
| R: five-snapshot recent mixture | 0.1368 | +0.0526 [+0.0436, +0.0615] |

Both current and recent play are substantially worse than the historical O4 average under this evaluator. R is only 0.0023 lower than C, far too little to close its roughly 0.053 gap to H. Thus this window argues **against historical averaging lag as the main explanation for the observed plateau**. Historical averaging appears to stabilize or improve play rather than conceal a better recent policy.

This result does not identify the regret network as the sole cause: sampled target bias or variance, optimization, insufficient fitting, and the induced current-policy dynamics remain distinct possibilities. The next useful tests should audit regret targets and fitting against a fixed policy or frozen data, rather than simply shorten the O4 history. A second window would establish whether the H–R ordering persists, but is less urgent than diagnosing why current play is weak. These are depth-one CALL scores, not exact exploitabilities; the paired intervals cover evaluation noise only, not variation across training runs.
