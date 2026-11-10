# PBS18: hidden sampled iterates with per-action resolving

## Question and matched comparison

Does privately sampling the CFR iterate fix the large regression from resolving
after every action? The previous comparison tested average/block,
average/per-action and sampled/block, but omitted sampled/per-action.

Run the missing cell at depths four and six, using the **same frozen
`capacity_rich/model.pt`**, 256 full alternating CFR+ updates per solve, and 64
private seed policies. Reuse the completed block and average results; no new
training or baseline reruns. Each seed represents a complete contingent policy.
Full-game BR sees the realization-equivalent mixture, not the private seed.
The finite mixture is evaluated exactly; it is not the infinite-randomness policy.

| Deployment | Depth 4 gap | Depth 6 gap |
|---|---:|---:|
| Average block (completed reference) | 2.20592% | 0.06559% |
| Average per action (completed reference) | 17.68634% | 11.72063% |
| Hidden sampled block, 64 seeds (completed reference) | 1.36958% | 0.18583% |
| Hidden sampled per action, 64 seeds | 15.75111% | 12.03635% |

The first three rows come from the
[matched comparison](2026-11-03_18-00-17_pbs18_search_deployment_comparison.md).

## What is coupled, and what differs from the reference algorithm?

- Each local solve draws one iterate with probability proportional to its update
  number. Both its action probabilities and subsequent belief likelihoods come
  from that selected strategy. Re-solving uses those propagated likelihoods.
- The card-deal kernel retains dependence between hands. We propagate each
  player's likelihood factor; these are not independent posterior marginals.
- The tested per-action variant keeps just the root action of each local solve.
  The block variant keeps all interior actions until the depth boundary.
- The existing 0.01% uniform action mixture remains in both variants and belief
  propagation. Subgames with no neural leaves use their averaged policy, as in
  the earlier comparison. In the per-action variant they can still be re-solved
  at the next action: this is an explicit remaining departure from pure sampled
  deployment and may matter when interpreting a poor result.

The released ReBeL CFR implementation returns the current iterate for both
sampling and belief propagation. Its sampled evaluation selects a linearly
weighted even half-iteration count, then recurses to subgame leaves. Our search
uses full two-seat updates and CFR+ regret clipping with linear strategy
averaging. The released Linear CFR recurrence, initial-iterate convention and
tiny belief smoothing are not identical. This comparison isolates deployment
frequency within our existing solver; it is **not** a claim of bitwise or
theoretical equivalence to ReBeL.
[Solver source](https://raw.githubusercontent.com/facebookresearch/rebel/main/csrc/liars_dice/subgame_solving.cc),
[recursive deployment source](https://raw.githubusercontent.com/facebookresearch/rebel/main/csrc/liars_dice/recursive_solving.cc).

## Correctness and efficiency

Eight tests passed before launch, covering local/global policy mapping,
hidden-seed realization weighting, and a new handoff regression test: a fake
solver returns different average and sampled policies, and the next local solve
must receive the ranges induced by the sampled policy including declared
smoothing. This directly checks the potential average-range substitution bug.

Eight seeds are constructed together. Local solves batch up to 8,192 roots,
bounded by 150,000 local public nodes. This is whole-policy enumeration for an
exact small-game test, not a measurement of online per-decision latency.
Seed-population scores are logged at 8/16/32/64. Each final policy is saved and
independently checked by CPU/FP64 full BR before proceeding.

## Run and artifacts

Started **3 November 22:22:24 UTC**, PBS VM58333403, session
`pbs18_sampled_receding`. GPU was idle with 109 GiB free. 5v5 is untouched.

- Launcher: `scripts/start_pbs18_sampled_receding.sh`.
- Log: `artifacts/pbs18_20261103/sampled_receding.log`.
- Results/policies: `artifacts/pbs18_20261103/sampled_receding/`.
- Runner: `scripts/compare_pbs18_deployment.py --modes receding_sample`.

No bootstrap retraining, new root gadget, or 30-claim experiment is part of this
comparison. A bad result alone would not disprove ReBeL; it would motivate
separating the terminal-average handoff, value errors and solver differences.

## Completed results

Both depths completed and passed independent CPU/FP64 full-BR verification.

![Matched deployment comparison](../../figures/pbs18_sampled_receding_20261103.png)

[Raw scores and independent checks](../../data/pbs18_sampled_receding_20261103.json).

- Depth 4: sampled per-action gap **15.75111%**, versus sampled block **1.36958%**; change **+14.38152 percentage points** (positive is worse). Construction took 23.8 minutes.
- Depth 6: sampled per-action gap **12.03635%**, versus sampled block **0.18583%**; change **+11.85052 percentage points** (positive is worse). Construction took 30.5 minutes.

These are exact scores of the 64-seed policies, not confidence intervals for the infinite mixture. The declared terminal-average exception and finite value/search approximations remain.
