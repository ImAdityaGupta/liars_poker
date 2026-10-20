# Proposed experiment: improve the 69-claim opening policy

**Written:** 19 October 2026, 21:47 UTC  
**Status:** executed 19 October; see the [result report](2026-10-19_22-44-00_69_claim_opening_multivalue_result.md). The opponent-generated continuation was replaced in this first run by an exact immediate-CALL menu addition after the initial responder diagnostic.  
**Primary question:** Can short, multivalued solving change a decision made in every game and improve a complete-game policy over the pinned D8M snapshot?

## Why move the test to the opening

The earlier [claim-56 proposal](2026-10-19_21-41-34_69_claim_multivalue_depth_limit_plan.md) is a useful solver calibration because it can be compared with a full-suffix solve. It is a poor primary policy experiment: only 6.20% of snapshot self-play games even reach claim ID 56 or later, and fewer have a particular seat deciding at exactly 56. The [claim-60 whole-game result](2026-10-19_21-11-16_69_claim_late_resolve_vs_j.md) had no demonstrated improvement against J. We should first give the candidate a chance to differ from the blueprint in ordinary games.

The first player must choose an opening claim in every game. This gives one public root, a known deal distribution, and no earlier opponent action requiring a root safety gadget. Solve **only that opening decision**. At the next public history (the announced opening claim), replace the remaining game with several opponent-dependent continuation values. This is the simplest 69-claim version of the multivalued-leaf mechanism in [Brown, Sandholm, and Amos (2018), Sections 4-5](https://papers.nips.cc/paper_files/paper/2018/file/34306d99c63613fad5b2a140398c0420-Paper.pdf). The solved opening strategy is a row of claim probabilities for each possible first-player hand. After the opening claim, the candidate follows its frozen snapshot for the rest of the game. Cache the solved rows for evaluation; real-time recomputation is unnecessary for this first test.

This **first-seat-only** change affects a decision in every game where the candidate is first. Report the first-seat whole-game result separately; a both-seat average would dilute it by roughly half because the second-seat candidate is still the snapshot. If the result merits it, extend to the second player's first response after each opponent opening claim, where root safety and prefix-range uncertainty become relevant.

## Fixed policies and arms

Blueprint: pinned D8M 42,752-iteration average snapshot at `artifacts/cfr69_plateau_D8M_42752i/average_policy`, metadata-plus-blobs SHA256 `7e1968341c374dc028e47a78058b940b8b2c005a07fa523d6c5d1b8565de604e`. Use the exact starting-hand chance distribution, including card-removal effects. Claim IDs are zero-based.

| Arm | First-player opening | After opening |
|---|---|---|
| B: blueprint | Snapshot | Snapshot |
| S: one continuation | Solve the opening with the opponent fixed to its snapshot at the leaf | Candidate snapshot |
| M: multivalued | Solve the opening while opponent chooses among several leaf continuations | Candidate snapshot |

For every opening claim `a`, hand pair `(h0,h1)`, and opponent continuation policy `k`, estimate `V[a,h0,h1,k]`: candidate's expected signed terminal return if it opens with `a`, then follows its snapshot, while the opponent follows `k`. The opponent's auxiliary choice of `k` is made at `(public opening claim a, opponent hand h1)`, and must be the **same across all possible candidate hands h0**. Solving the resulting finite zero-sum opening game, by CFR+ or an equivalent matrix-game method, produces the opening rows. One opponent option must reproduce S; verify this numerically.

Start M with snapshot opponent plus two fixed deviations: stronger CALL preference and stronger raise preference, with documented probability multipliers and legal-action normalization. Generate one further opponent response to the resulting candidate opening plus candidate snapshot continuation, then add it as an option and re-solve. Keep **J out of the menu** for the initial test; it is an independent fixed-opponent score. The generated response must be fixed before final evaluation. These few options give robustness only against their span; they are not an exact Nash or safety guarantee.

## Value-estimation gate

The opening is far too early for the exact leaf-value enumeration used at claim 56. Before solving S or M, benchmark a small, reproducible rollout batch from each of several opening-claim blocks and both hands. Use complete games, exact CALL truth, and common random numbers or other measured variance reduction across options. Sample hand pairs from their legal chance distribution while covering rare hands and claims; store enough `(a,h0,h1,k)` data to fit or tabulate the required leaf values. Record sample allocation, wall time, model version, and confidence or held-out error **by claim block and policy-changing action**, not only one overall MSE.

Prefer direct empirical values if the table is tractable. If a predictor is required, train it only on data separate from the final game evaluation, and audit it against fresh rollouts on both blueprint-chosen and solver-favored claims. The prior [69-claim depth-one learned-continuation pilot](2026-10-13_22-25-18_69_claim_depth1_frozen_continuation.md) found no gain over its cheaper CALL-leaf control despite a fit that beat a constant-value baseline; therefore predictive MSE alone is insufficient. Re-estimate the predicted gain for the final selected opening policy using independent rollout data. If the proposed policy is driven by poorly estimated rare actions, collect more values there before evaluating it as a candidate.

## Complete-game evaluation

Freeze B, S, and M before scoring. Run the candidate in the **first seat** against J on paired starting deals and common action randomness. Score actual complete games; do not report the leaf model's predicted value as achieved return. Begin with a throughput/variance pilot, then choose the required game count from the paired standard error and the improvement size of interest. The existing high-precision D8M-versus-J result gives an absolute baseline, while the paired run estimates the difference. Report the paired difference and confidence interval for M-B, S-B, and M-S. Repeat on fresh seeds if model or menu choices were changed after seeing the pilot.

Also evaluate against snapshot self-play and a held-out responder that reacts to the **modified** policy, not solely the frozen depth-one responder to the original snapshot. Report these opponents separately: beating J does not establish lower exploitability, and resistance to a limited responder does not prove safety. Track the chance-weighted fraction of hands for which the opening row changes materially, the actual probability of a different sampled opening action under common uniforms, action-mass movement by claim block, and conditional score by hand/claim block. These diagnostics reveal whether the solver had substantial opportunity to change play and whether value errors are driving any change.

Predeclare a practical comparison threshold after a short variance pilot. The result is promising only if a held-out whole-game score improves beyond its uncertainty, the change is not concentrated in a few poorly valued hand/claim cells, and performance against held-out response does not show an offsetting large loss. If M and S are indistinguishable, the extra menu has not earned its cost. If both are nearly identical to B, that is evidence of little opening headroom *under the tested continuation model*, not proof that test-time solving cannot help later decisions.

## Scope, next step, and compute

This experiment tests a deliberately narrow policy overlay with **100% first-seat decision opportunity**. It does not yet implement nested solving, a root gadget, or changes in the second seat. A positive result justifies adding the second player's first response, followed by further actual decisions and root counterfactual-value constraints. The old claim-56 experiment can be reduced to a few implementation checks for leaf-choice information sets and one-option equivalence; its conditional score is not a gate for trying the opening policy.

First benchmark rollout generation, leaf-value fitting (if needed), and game scoring on an existing machine. The opening solver itself is small; producing reliable values for many hands, claims, and opponent options is the likely bottleneck. Use the measured CPU/GPU profile to choose any extra VM, rather than assuming a faster GPU or a larger CPU rental is needed. Record the measured hourly rate if one is later rented. Preserve all current rented instances unless the user changes that instruction.

Save the chance table and policy hashes, rollout seeds and dataset partitions, leaf-value diagnostics, solved opening rows, paired game records, timers, and a run manifest under `artifacts/`; put the compact result and figures under `docs/data/`, `docs/figures/`, and `docs/experiments/69_claim/`. Add the completed result to the experiment index.
