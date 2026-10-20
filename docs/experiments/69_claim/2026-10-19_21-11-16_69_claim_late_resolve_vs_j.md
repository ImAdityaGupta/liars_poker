# On-demand claim-60 CFR+ against June J

**Run date:** 19 October 2026  
**Question:** Does a 100-iteration full-suffix solve at the snapshot player's first decision with latest claim ID 60+ improve its whole-game win rate against the established June `0240m` policy J?

## Policies and method

The candidate baseline is the pinned D8M 42,752-iteration average snapshot, SHA256 (metadata followed by blobs) `7e1968341c374dc028e47a78058b940b8b2c005a07fa523d6c5d1b8565de604e`. J is the same June `0240m` policy used by the project's existing [D8M versus J benchmark](2026-10-16_11-36-06_69_claim_plateau_forks_first_results.md#4-against-j); its local metadata and blob hashes were verified after transfer to the cheap VM.

For each of 20,000 sampled starting-hand pairs, we tested the candidate in both seats, swapping the pair between seat tests. The snapshot and J played until either the game ended or the candidate **first received a decision** with latest claim ID at least 60. Before that point, baseline and modified candidate policies are identical, so their game-value difference is exactly zero. At a trigger, we solved the complete remaining claim suffix using CFR+ for 100 iterations and the joint private-hand posterior implied by *snapshot self-play* at that exact public history. We then enumerated every remaining action for the dealt hands under baseline-versus-J and resolved-versus-J play. This yields the exact conditional win-probability difference for that hand pair and public root, avoiding sampled terminal outcomes. Averaging these differences, including zero for no-trigger games, estimates the whole-game change against J.

This run changes **only the candidate's policy** at and after its first eligible decision; J keeps playing J. The resulting policy has no root-value safety gadget. The root posterior used by CFR+ is the snapshot self-play posterior, which need not match the posterior induced by J. The evaluator measures a fixed-opponent head-to-head difference, **not exploitability**. Claim IDs are zero-based.

## Result

| Metric | Result |
|---|---:|
| Paired prefix games per candidate seat | 20,000 |
| Candidate late-decision triggers, both seats | 716 |
| Distinct public roots solved | 539 |
| Runtime | 546 s (9.1 min) |
| Baseline D8M win rate vs J, prior 5.7M-trajectory benchmark | 53.4337% [53.3948%, 53.4725%] |
| **Modified minus baseline win rate vs J** | **+0.0072 percentage points** |
| Paired normal 95% interval for difference | **[−0.0047, +0.0191] percentage points** |
| Paired-game bootstrap 95% interval for difference | [−0.0049, +0.0192] percentage points |
| Estimated modified win rate using prior baseline as anchor | 53.4408% |

The point estimate is small and its interval includes zero. This run **does not establish an improvement against J**. The large prior baseline sample estimates the absolute snapshot score; the paired prefix run estimates only the difference. The absolute modified score inherits uncertainty from both samples.

By candidate seat and first eligible claim block, the contribution to the *both-seat* win-rate change was:

| Candidate seat | First eligible claim block | Triggers | Mean difference at trigger | Contribution to overall win rate |
|---|---|---:|---:|---:|
| First | Full house, IDs 60–62 | 136 | +0.266 pp | +0.00090 pp |
| First | Quads, IDs 63–68 | 229 | −0.003 pp | −0.00002 pp |
| Second | Full house, IDs 60–62 | 116 | +2.162 pp | +0.00627 pp |
| Second | Quads, IDs 63–68 | 235 | +0.003 pp | +0.00002 pp |

The apparent gain is concentrated in full-house roots with the candidate in the second seat. Individual conditional differences can be very large in either direction. For example, one first-seat candidate at claim 62 lost 90.1 percentage points of conditional win chance: its snapshot row called 97.7% of the time, while the resolved row called 7.6% and mostly raised to the final quads claim. For that dealt hand pair, the root posterior probability under actual snapshot-versus-J play was about **77 times** the probability under the blueprint self-play posterior used by the local solve. This is a real policy/range mismatch in the replay, not a sampled terminal-outcome artifact. Another root produced an approximately 99.3-point conditional gain. Those rare events widen the interval and warrant caution before calling a small aggregate point estimate progress.

## Interpretation and next decision

The late full-suffix solve is computationally practical **when invoked only at an actual candidate decision**: the whole 20,000-pair, both-seat comparison took about nine minutes on the existing RTX 3060 VM. This is much cheaper than evaluating the policy against its own depth-one responder, which asks about many hypothetical late histories and therefore invokes many more solves. The previous depth-one run was stopped after being superseded by this J test; its partial output was preserved locally.

The current unguarded resolver has no demonstrated whole-game win-rate benefit against J, despite local gains against a depth-one responder at selected roots. Its range mismatch can produce severe losses on particular hands. A sensible next test would keep claim ID 60 and add a conservative guard or blueprint fallback, then compare that variant against the *same* J setup on paired seeds. This report does not claim that any particular guard will improve the score.

## Artifacts

- Evaluator: `scripts/run_cfr69_late_resolve_vs_j.py`
- Event replay: `scripts/inspect_cfr69_late_vs_j_event.py`
- Saved large-loss event replay: [`replay3124.json`](../../../artifacts/cfr69_late_vs_j_20261019/replay3124.json)
- Summary and bootstrap: [`cfr69_late_resolve_vs_j_20261019.json`](../../data/cfr69_late_resolve_vs_j_20261019.json)
- VM manifest, final status, and all 716 triggered hand-pair continuations: [`manifest.json`](../../../artifacts/cfr69_late_vs_j_20261019/manifest.json), [`status.json`](../../../artifacts/cfr69_late_vs_j_20261019/status.json), [`triggers.jsonl`](../../../artifacts/cfr69_late_vs_j_20261019/triggers.jsonl)
- The copied final status and trigger files were SHA256-verified against the VM (`9ee095af4cc300d8d1e39265586763ad9b99c2641b1f7af75df610efc9a71887`, `69281d48776b30d8344e343571b466fd06172af586b76095f5bb61da5eae3ac8`).

The rented VM remains running by request.
