# 2v5: one later CFR+ decision using measured continuation values

## Motivation and scope

After the poor repeated-search/value-network pilot, test a narrower use of
test-time compute: retain the strong hybrid, improve one later decision using
rollouts, then follow that same hybrid for the rest of the game. No new neural
value model, no new full continuation column, no additional training control.

The source is `artifacts/showdown_2v5_meta_20261031/baseline` on VM58333403.
P1 alone changes: its third decision, after four public claims. Its opening and
second decision remain unchanged. P2's target policy is unchanged; evaluation
constructs a fresh P2 D1 attacker against each modified P1 policy.

Production continuation work was safely paused for this isolated pilot. Other
VM training was left running. Results and root solutions are in
`artifacts/showdown_2v5_meta_20261031/rollout_resolver_20261102/`.

## The local game

For a reached public history, compute exact deal probabilities and multiply by
both seats' action likelihoods under the source hybrid. Normalize to obtain a
joint posterior, retaining card removal. This assumes the reference opponent's
past play: **unsafe resolving**, with no root gadget or per-hand guard guarantee.

P1 can call or make ANY legal raise, separately for every private hand. After
seeing that action, P2 privately chooses a continuation option for its hand:

1. Source hybrid P2 continuation.
2. Full receding D1 against the frozen source P1 policy.
3. Always call.

P1 follows the source hybrid after its local action. The frozen D1 option is
not recomputed against the locally changed action distribution; the independent
whole-game evaluation does recompute D1 against the actual modified policy.
Thus the menu is deliberately restricted, and local improvement need not imply
whole-game improvement.

The payoff tensor has axes `[P1 hand, P2 hand, action, menu]`. Menu choice depends
on the observed action AND P2 hand; a single menu choice before observing the
raise would be a different, weaker opponent. CFR+ uses exact local backups on
this estimated tensor, simultaneous regret updates, and linear averaging.

Reference play remains feasible because every legal action is retained. Test
25% resolved + 75% reference, and 100% resolved, using the same saved solutions.
These mixtures reduce the extent of the change; they are not safety guarantees.

## Rollouts and reproducibility

- Enumerate all 4,896 compatible hand pairs per root/action.
- Initial policy uses two replicas per entry, 100 CFR+ updates.
- CALL outcomes are exact, including at intermediate rollout steps: accumulate
  the call expectation and sample only conditional raises with remaining mass.
- Common random draws across sibling actions and menu options, keyed by public
  root, deal, replica and absolute turn. Separate stream for held-out values.
- Frozen D1 choices are cached by public history/all hands.
- Trajectory batch 131,072; policy inference stays GPU batched.
- Save all solved policy rows. Every requested eligible root is resolved: cache
  coverage does not determine whether the policy intervenes.
- After this one decision, the policy is exactly the source again.

The on-demand policy is reproducible from source hybrid, configuration, keyed
randomness and saved rows. Query order does not control the random stream.

## Checks

Five initial tests pass locally and on the VM: private/action-dependent menu
choice, hand-dependent solver improvement, zero-support handling, keyed RNG
batch/order invariance, and exact analytic rollout comparisons for BOTH seats
with asymmetric hand counts. The rollout test compares different trajectory
batches. A live zero-mixture replay check reproduces the original tensor D1
evaluator before evaluating changed policies.

## Initial timing and independent-value checks

An 8,192-game source self-play discovery reached P1's third decision in
**27.856%** of games, across 1,400 public roots. This is not its frequency
against D1; actual evaluation reach is tracked separately.

| Public history, zero-based claims | Training values, 2 replicas | CFR+, 100 updates | Independent values, 4 replicas |
|---|---:|---:|---:|
| `(9,10,21,51)` | 0.300s | 0.048s | 0.124s |
| `(3,4,5,6)` | 1.416s | 0.048s | 1.215s |

At 100 updates the fully resolved policy's held-out restricted-menu gains were
approximately **+0.9675 pp** and **+1.7486 pp**, respectively. At 25% mixture,
they were +0.2419 pp and +0.5191 pp. These are local estimated-objective gains,
not whole-game wins or certified improvements against all opponents.

## Whole-game evaluation

Fresh D1 queries the actual modified P1 rows, including hypothetical raises,
and updates beliefs using those rows. It is not a replay of the frozen menu D1.
Use paired deals/action-uniform streams for source and modified targets; each
still receives its own D1 actions. Save raw scores and paired-difference CIs.

Initial budget: 64 games, chunks of eight, a five-minute evaluation wall budget.
If a budget expires, completed batches remain saved; the unfinished batch is
not counted and no unevaluated roots silently fall back to the source.

### Completed pilot: 64 games per policy

All percentages below are P1 wins against **that policy's own fresh P2 D1**.
Intervals are approximate 95% sampling CIs; paired intervals use matched draws.
This small pilot can detect a large failure, but cannot establish a small gain.

| Policy | P1 win rate [95% CI] | Paired change from source, pp [95% CI] | Games reaching P1 third decision |
|---|---:|---:|---:|
| Source hybrid | 38.177% [29.101, 47.253] | Reference | — |
| 25% resolved / 75% source | 38.408% [29.002, 47.814] | +0.231 [-3.482, +3.945] | 14.063% |
| Fully resolved | 22.428% [13.205, 31.650] | -15.750 [-22.767, -8.732] | 34.375% |

These final numbers supersede the more optimistic 48-game interim estimate.
The quarter mixture is **inconclusive**; full replacement substantially fails
against its fresh D1 attacker despite improving the local menu objective.

Total evaluation run time was **263.6 seconds**. The first mixture built 1,213
public-root solutions: 192.7 seconds obtaining values and 52.1 seconds solving
CFR+. The full replacement reused those same deterministic solutions, but its
attacker was recomputed against its own action probabilities. Hypothetical D1
queries cause far more root solves than actual played games; the fresh attacker
is the principal reason this evaluation is expensive.

### Interpretation and limitations

The local game assumes the source opponent's reach distribution, and its menu
D1 is frozen against source P1. A fresh attacker can change both where it takes
the game and how it responds to the new P1 action likelihoods. Neither the
posterior nor the menu is guaranteed to cover that behavior. Full replacement
more than doubles actual intervention frequency versus the quarter mixture.
This is evidence that evaluating only a frozen opponent would miss a material
change; it does not by itself identify which local assumption causes the loss.

Rollout noise and insufficient CFR iterations remain separate possible issues.
A small audit below varies these on saved roots. Improving a restricted-game
objective, even using independent rollout estimates, is not a safety guarantee
or evidence of improved whole-game exploitability. No pilot policy is promoted.

## Sample and solver budget audit

Reused the two benchmark roots, comparing 2 versus 8 training replicas and
20/100/500 CFR+ updates. Held-out estimates use the independent four-replica
stream. The local gap is the exact best-response bound for the **estimated
restricted game**, expressed in win-rate percentage points, not full-game
exploitability.

| Root | Replicas | Updates | Restricted-game gap, pp | Held-out gain, full replacement, pp |
|---|---:|---:|---:|---:|
| `(3,4,5,6)` | 2 | 100 | 0.3690 | +1.7486 |
| `(3,4,5,6)` | 2 | 500 | 0.0235 | +1.9331 |
| `(3,4,5,6)` | 8 | 100 | 0.3771 | +1.9020 |
| `(3,4,5,6)` | 8 | 500 | 0.0241 | +2.1410 |
| `(9,10,21,51)` | 2 | 100 | 0.0020 | +0.9675 |
| `(9,10,21,51)` | 2 | 500 | 0.0003 | +0.9681 |
| `(9,10,21,51)` | 8 | 500 | 0.0003 | +0.9681 |

The later root is effectively solved at 100 updates; the earlier root benefits
from 500. Eight-replica values took 3.64s at the early root and 0.285s at the
later root; 500-update solves took 0.25–0.43s. These are different cache/warm-up
conditions from the initial benchmark, so not a controlled scaling ratio.

There is some room to improve sample/solver budgets, but these two roots do not
show a large local optimization failure. They cannot explain or rule out noisy
failures elsewhere. The next substantive change should address opponent ranges
and candidate-adapted responses, rather than assume extra CFR alone resolves
the whole-game regression. No additional whole-game experiment was launched.

Production and its original queued follow-ups resumed after the audit. All
pilot root solutions and raw paired scores remain on the VM; compact results
are saved in [local JSON](../../data/showdown_rollout_resolver_20261102.json).

## Files

- `scripts/showdown_rollout_resolver.py`: values, menu CFR+, one-decision adapter.
- `scripts/run_showdown_rollout_resolver.py`: timing and fresh D1 evaluation.
- `scripts/audit_showdown_rollout_budget.py`: sample/update budget checks on the
  same saved roots with independent held-out payoff estimates.
- `tests/test_showdown_rollout_resolver.py`: correctness checks.
