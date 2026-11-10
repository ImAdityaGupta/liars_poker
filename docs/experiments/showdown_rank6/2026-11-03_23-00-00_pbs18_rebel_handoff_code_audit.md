# PBS18: code audit of ReBeL's handoff and our deployment variants

## Conclusion

The user's interpretation is correct: the paper's recursive algorithm proceeds
to a local subgame leaf, and the released sampled evaluation retains the local
interior policy before recursing at that boundary. Our sampled-block variant
follows that structure. Our per-action variant deliberately replaces interior
policies, so it is a different algorithm and is not a direct test of that
construction. There is no basis for expecting more frequent replacement to
monotonically improve exploitability.

The audit found a concrete additional departure: per-action deployment switches
to an averaged policy when its local tree reaches terminal outcomes, but still
keeps only the root action and resolves again. This reinstates average-range
replanning inside terminal subgames. Its numerical contribution to the measured
regression has not been isolated.

## Reference behavior

In `compute_sampled_strategy_recursive_to_leaf`, ReBeL samples an iteration
count. `compute_strategy_recursive_to_leaf` copies all interior actions, updates
beliefs using the solver's belief-propagation strategy, and calls another solver
only at a nonterminal leaf. For CFR, both sampling and belief propagation return
`last_strategies`. The repository also contains per-action and training sampling
paths; their existence does not make arbitrary per-action replacements the same
as the sampled evaluation construction.

[Recursive implementation](https://github.com/facebookresearch/rebel/blob/main/csrc/liars_dice/recursive_solving.cc),
[CFR implementation](https://github.com/facebookresearch/rebel/blob/main/csrc/liars_dice/subgame_solving.cc).
The guarantee in [section6](https://arxiv.org/html/2007.13544v2#S6) concerns its
specified algorithm under value-accuracy/search assumptions. Code inspection
cannot establish the required accuracy of a learned value function.

## What our code does

| Item | Code location | Audit finding |
|---|---|---|
| Retain a block | `scripts/pbs18_search_audit.py:57` | Block mode selects every local edge, maps it into the full policy, and marks interior nodes covered. |
| Replace after each action | Same selection, `stride==1` | Selects only root edges. Only that node is covered; later iterations of the outer loop build new solves for its children. |
| Select an iterate | `scripts/pbs18_core.py:194` | Copies the actual strategy after the chosen full alternating update; no substitution of the averaged strategy at neural-leaf solves. |
| Belief handoff | `scripts/pbs18_search_audit.py:93` | Each actor's likelihood is multiplied by the actual deployed action probability. Other-seat likelihood is preserved. |
| Terminal exception | `scripts/pbs18_search_audit.py:65` | With default `terminal_average=True`, no iterate is sampled when there are no neural boundary nodes. |
| Averaging within a solve | `scripts/pbs18_core.py:169` | Linear iteration weights times own reach times action probability, then normalize. |
| Combining complete hidden-seed policies | `scripts/pbs18_hidden.py:6` | Own reach weights only; then normalize. The opponent's reach is not used to infer our private seed. |
| Leaf queries | `scripts/pbs18_core.py:113` | Queries each iteration's leaf likelihood factors, multiplying predicted conditional values by opponent/deal mass for counterfactual backups. |

For the terminal exception, block mode retains the whole averaged terminal
continuation: it does not later overwrite its interior nodes. Per-action mode
does overwrite them. Consequently it is inaccurate to describe our current
per-action experiment as sampled-iterate solving at every decision throughout
the game.

The terminal condition is broader than the explicit `exact_tail=4` rule. A local
tree also has no neural boundary whenever its remaining claims fit within its
requested depth. A large early raise can therefore trigger this behavior early
in a game. We cannot dismiss it as affecting only rare long histories.

## Remaining differences from a faithful reference reproduction

- Our recurrence is alternating CFR+ (negative cumulative regrets clipped),
  with linear strategy averaging. The reference Linear CFR discounts signed
  regrets and accumulated strategy. Linear averaging alone is not Linear CFR.
- Our samples are full updates1..T, weighted by update number. The reference
  sampled evaluator includes its initial iterate among weighted even
  half-iteration counts. Update accounting and initialization differ.
- We add0.01% uniform action probability after solving and propagate those
  smoothed policies. This is not identical to the reference's tiny numerical
  reach smoothing. Search evaluates unsmoothed iterates, so literal identity
  between a training query and a deployment query is not established.
- Our game has correlated card deals; the reference dice game has independent
  private rolls. Our likelihood factors and deal kernel deliberately account
  for that difference. These factors are not independent posterior marginals.
- The exact evaluator attacks a finite64-seed mixture. It correctly hides each
  player's seed, but this is not an evaluation of the infinite seed population.
- Learned-value error is not uniformly certified. Structural resemblance alone
  cannot establish the paper's approximation guarantee.

## Focused checks

Existing tests verify sampled-to-next-root beliefs and realization equivalence
against fixed opponents, including independently chosen private seeds for the
two seats. Two additional small CPU checks in
`tests/test_pbs18_handoff_contract.py` directly inspect the audited distinction:

1. A terminal block makes one solve and preserves its entire returned average;
   per-action deployment invokes additional terminal solves with no sampled
   iteration.
2. A synthetic selected iterate differs from the average at every interior node;
   sampled-block deployment copies all its interior actions correctly.

Both additional tests passed. No running solver, recipe, or saved policy was changed by this audit. The ongoing
comparison continues under its declared original settings. These checks establish
control flow and mixture accounting, not a numerical bound on value error.

## Interpretation and next priority

The completed depth4 per-action gap15.75111% is a result for our overlapping,
partly averaged replanning heuristic. It is not evidence against ReBeL's block
construction. The relevant current block results remain1.36958% at depth4 and
0.18583% at depth6 for64 seeds with the matched frozen network.

Keep the sampled block as the main reference, audit solver conventions if a
faithful reproduction is wanted, and focus learning on beliefs encountered at
its boundaries. Removing the terminal-average exception would isolate one
per-action deviation, but would not by itself establish safety or restore the
discarded parent continuation. No extra experiment is launched by this audit.
