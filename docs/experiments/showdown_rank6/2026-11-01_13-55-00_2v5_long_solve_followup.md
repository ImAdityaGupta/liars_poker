# 2v5: longer solves with the final continuation menu

## Question

Is the limited improvement partly caused by insufficient CFR+ solving compute?
Extend the final planned meta-round solve, holding its continuation estimates,
menu, suffix and deals per update fixed. This isolates extra solving from new
opponent columns or fresh Monte Carlo leaf estimates.

## Automatic schedule

VM58333403 runs `showdown_long_solve` independently of the laptop. It waits for
all four meta rounds and their final optimized-start diagnostics, then takes
the existing GPU ownership locks. The 4v4 run stays parked.

For each seat, P1 then P2:

1. Copy the final round's compressed 2,000-update checkpoint into the follow-up
   directory, preserving regrets, averages and RNG. Keep the original intact.
2. Resume to **8,000 total updates**, using the same **32,768 deals per
   traverser/update** and the exact same ordered continuation columns.
3. Save playable policies at **4,000 and 8,000**. Rolling checkpoints remain
   compressed. No continuation values are rebuilt.
4. Evaluate the 2k reference and both extended policies against their own fresh
   receding D1 and against all saved optimized-start attackers from rounds0–4.
   Each comparison uses **1,048,576 games**, with sampling CIs.

Saved-attacker replays freeze BOTH the original attacker's early tables and its
D1 reference policy. The new target is used to integrate actual outcomes; it
does not redefine the historical attacker. These are fixed-attacker tests, not
new optimized-start + own-D1 diagnostics for the 4k/8k policies. Evaluation
streams are shared across candidates within each comparison family.

The 4k/8k evaluations run after that seat's 8k solve finishes. Continuation
samples remain noisy; more CFR iterations cannot remove leaf-estimation error.

## Storage and controls

Existing approved lossless archiving of completed intermediate exports runs
after the original queue releases ownership. Final policies, checkpoints and
all continuation columns remain directly available. No additional pruning or
automatic deletion of checkpoints is enabled.

Run directory: `artifacts/showdown_2v5_meta_20261031/long_solve`.
Queue state/log: `long_solve_queue.json` / `long_solve_queue.log` in its parent.
The existing [dashboard18807](http://localhost:18807) displays follow-up status
and numerical results separately from the meta-round scores.

To cancel while waiting, create `PAUSE_LONG_SOLVE` in the parent. To pause an
active follow-up, create `long_solve/PAUSE`; resumable solve/evaluation files are
retained. Resource failures are recorded as blocked rather than weakening the
menu or discarding data. A VM reboot requires relaunching the queue helper;
ordinary laptop disconnection does not interrupt it.

## Completed results (2 November)

Both seats completed the 8k extension and all scheduled 1,048,576-game
evaluations. These are target-player win rates against their own fresh D1:

| Updates | P1 wins [95% sampling CI] | P2 wins [95% sampling CI] |
|---:|---:|---:|
| 2,000 | 33.5962% [33.5329, 33.6596] | 65.2736% [65.2295, 65.3177] |
| 4,000 | 33.6628% [33.5989, 33.7267] | 65.5086% [65.4587, 65.5585] |
| 8,000 | 33.6334% [33.5680, 33.6987] | 65.6699% [65.6235, 65.7162] |

P1 shows little change. P2 improves by about 0.396 percentage points against
own D1, with corresponding gains against the saved historical attackers.
Against the saved round-4 optimized attacker, P2 rises from 65.3233% to
65.7358%; P1 falls from 33.8034% to 33.6589%. Those saved-attacker results are
not fresh optimized-start evaluations of the extended policies.

Normal 2k meta rounds resumed separately: round 5 completed for both seats,
and round 6 P2 was interrupted at update 1,088 by the VM stop. Its saved
checkpoint was resumed on 2 November. The continuation still uses the original
2k-policy line, as scheduled; it does not silently adopt the 8k branch.
[Saved recovery/result evidence](../../data/showdown_recovery_20261102.json).

## Checks

Four targeted local tests passed: both-seat saved-D1 reference selection,
equivalence of legacy replay and explicitly selecting the current reference,
and the existing durable-progress/dashboard checks. Python compilation passed.
The follow-up uses the already-tested parallel gather and compressed restore
paths. Original meta solve settings remain unchanged.
