# 69 claims: extend the guarded first-response LP to 200 roots with a first-only menu

The [playable policy explainer](../../explainers/69_claim_p22_200_root_guarded_lp_snapshot.md)
lists the laptop paths, component sizes, and decision rule for the saved
P22 + 200-root policy.

**Launched:** 21 October 2026, 00:54 London time, on Vast RTX 5090 instance
`55757575`. The VM was already rented and remains running. The 100-root LP
policy and source artifacts are read only. New artifacts are under
`artifacts/cfr69_panel200_first_only_20261021/` on that VM. The [live
dashboard](http://127.0.0.1:18786/) is available through the local SSH tunnel;
it shows value-column progress, solved roots, and whole-game scores as they
arrive. The dashboard server and run are separate `tmux` sessions.

## Policy and local game

P1 opens with P22. At the original 100 balanced roots, P1 uses the saved
guard-objective [full LP policy](2026-10-20_19-15-00_69_claim_guard_objective_test.md)
without re-solving it. At roots 101–200 in the same balanced ranking, this
experiment solves a new guarded LP. P1 uses B at every other first-response
root and at every later decision. There is no test-time solving.

The new-root P2 menu is B, J, always-call, and **first-only depth-one R3**:
P2 chooses its first remaining action using depth-one lookahead against
P22+B at that root, then follows B. All source policies used B at these new
roots, so the first-only R3 choice is identical there to first-only R0. The
[cost probe](2026-10-20_06-45-30_69_claim_responder_cache_and_root_coverage.md)
checked this with matched rollouts. Each nonterminal leaf/hand-pair value
uses eight sampled continuations. Calls are exact. The LP maximizes
chance-weighted entered-game P1 value subject to the estimated per-P2-hand
B-reference bound on this **four-option** menu, with `1e-6` numerical
tolerance. This guard is relative to the menu and estimated values; it is
not an exact full-game safety guarantee.

The second 100 roots add 65,127,330 enumerated raised-leaf/hand-pair rows.
Their exact first-response game mass is 5.14 percentage points against B,
7.24 against J, and 15.12 against frozen R22. The [reach figure](../../figures/cfr69_first_response_panel_100_to_200_reach.png)
shows which new public roots contribute most.

## Run and checks

The one-root smoke at `(10,24)` completed all three value columns and the
guarded LP using one continuation draw. Its in-menu maximum P2 gain over
the B reference was `1.07e-6`, within the configured tolerance plus audit
slack. The full run then started with eight draws. It saves each completed
column, policy table, root summary, and status before advancing, so it can
resume without repeating completed roots. Its runner is
[`run_cfr69_panel_extension_first_only.py`](../../../scripts/run_cfr69_panel_extension_first_only.py);
the read-only dashboard is
[`monitor_cfr69_panel_extension.py`](../../../scripts/monitor_cfr69_panel_extension.py).

After solving all 100 new roots, the runner evaluates the saved 100-root LP
and the extended 200-root LP on matched deals against fixed J, fixed B,
and each policy's own fresh full-game depth-one P2 responder. Fixed-opponent
tests use 16 × 8,192 games per policy; depth-one tests use 64 × 16,384.
The resulting table will report P1 win rates and paired differences. Those
depth-one scores measure discovered vulnerability to one approximate
responder, not exact exploitability.

## Results

All 100 new roots solved and both complete P1 policies were evaluated. The
run took about **45 minutes** from manifest creation to the final evaluation
status. The maximum in-menu P2 gain beyond the B-reference bound was
`1.16e-6`, within the `1e-6` tolerance plus numerical audit slack. Mean
unweighted total-variation distance from B over the 100 new-root hand rows
was `0.461`. These are substantial local policy changes; their game weight
depends on P2's chosen raise.

| P2 opponent | P1 win, saved 100-root LP | P1 win, extended 200-root LP | Paired P1 gain, approximate 95% game-sampling interval |
| --- | ---: | ---: | ---: |
| Fixed J | 52.2830% | 52.3085% | +0.0255 pp [−0.0123, +0.0633] |
| Fixed B | 49.2105% | 49.2557% | +0.0452 pp [+0.0148, +0.0755] |
| Each policy's own corrected fresh depth-one responder | 42.3363% [42.2601, 42.4125] | 41.9388% [41.8665, 42.0111] | -0.3975 pp [-0.4351, -0.3599] |

**Correction (21 October):** the batched depth-one responder's lookahead
bypassed saved P1 response rows at two-claim histories. Its earlier 49.2014%
and 49.7467% scores for these composite policies are invalid. Corrected
scores are 42.3363% for the 100-root policy and 41.9388% for the 200-root
policy. The fixed B and J comparisons above are unaffected. Each depth-one
score is a policy-specific approximate attack, not exact exploitability;
the paired difference compares each target with its own policy-specific
responder, so it describes the candidate-attacker pairs rather than isolating
the P1 policy change alone.

The exact 100 policy tables, root summaries, manifest, progress log, and
evaluation scores were copied to local ignored
`artifacts/cfr69_panel200_first_only_20261021/`. The 155 KiB policy/result
archive is `artifacts/cfr69_panel200_first_only_policy_20261021.tgz` and its
SHA-256 is `25e5f6dcc075bcf75c329fcb8cfe8a4005d8d3e651d58bccbebe15ed23b2fa47`;
the local copy matched. Raw B/J/R3 leaf columns and the responder choice cache
remain on the still-running VM under the run root (893 MiB total). The
dashboard remains available.
