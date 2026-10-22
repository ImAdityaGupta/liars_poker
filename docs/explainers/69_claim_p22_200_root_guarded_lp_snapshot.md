# How the P22 + 200-root guarded LP policy is stored and played

**As of 21 October 2026.** This is the player-1 policy evaluated in the
[200-root experiment](../experiments/69_claim/2026-10-21_00-56-00_69_claim_panel200_first_only_lp.md).
It is a fixed policy: the LPs were solved during the experiment, and play
requires table lookups and the B network, with no LP or CFR solve at test time.

## Where it is on this laptop

The repository root is `C:\Users\adidh\Documents\liars_poker`. Paths below
are relative to that root. **There is currently no single self-contained
snapshot directory**: the playable policy is assembled from these four saved
components.

| Component | Local path | On-disk size |
| --- | --- | ---: |
| B checkpoint, the fallback and later-play policy | [`artifacts/cfr69_opening_rollout_bench_20261020/base_policy/`](../../artifacts/cfr69_opening_rollout_bench_20261020/base_policy/) (`blobs.npz` and `metadata.json`) | 9,000,824 bytes |
| P22 opening table | [`artifacts/cfr69_meta_20261020/iteration_21/opening_policy.npy`](../../artifacts/cfr69_meta_20261020/iteration_21/opening_policy.npy) | 34,904 bytes |
| Original 100 guarded LP response tables | [`artifacts/cfr69_guard_objective_20261020_full/roots/`](../../artifacts/cfr69_guard_objective_20261020_full/roots/) | 2,773,208 bytes |
| Additional 100 guarded LP response tables | [`artifacts/cfr69_panel200_first_only_20261021/roots/`](../../artifacts/cfr69_panel200_first_only_20261021/roots/) | 2,390,672 bytes |

Together these playable files occupy **14,199,608 bytes (13.54 MiB)**. If B
is already available, the P22 opening and all 200 response tables add
**5,198,784 bytes (4.96 MiB)**. Each response root has its own
`roots/cXX_rYY/policy_guard_objective.npy` file. The local
[`manifest.json`](../../artifacts/cfr69_panel200_first_only_20261021/manifest.json)
records the P22 and B hashes and names the original 100-root source.

The [`balanced_first_response_panels.json`](../../artifacts/cfr69_first_response_bench_20261020/balanced_first_response_panels.json)
file identifies the ordered 200 public roots; its first 100 entries use the
original directory and its next 100 use the additional directory. The small
[`cfr69_panel200_first_only_policy_20261021.tgz`](../../artifacts/cfr69_panel200_first_only_policy_20261021.tgz)
archive contains the additional tables and results only. **It is not a
standalone policy snapshot**: it omits B, P22, and the original 100 tables.
These `artifacts/` files are ignored by Git, so a code checkout alone does
not contain the policy.

## Decision rule

The policy is for P1. Let `c` be P1's opening claim and `r > c` P2's first
raise. A root `(c, r)` is the public two-claim history at which P1 makes its
first response. For a P1 private hand, play as follows:

1. **Opening:** sample P1's first claim from the corresponding hand row of
   `opening_policy.npy` (P22).
2. **First response to P2's raise:** if `(c, r)` is among the first 100 roots
   in the balanced panel, use its table in the original LP directory. If it
   is among roots 101–200, use its table in the additional directory. Select
   the row for P1's private hand and sample `CALL` or a legal higher claim
   from that row. At an unlisted root, use B.
3. **All later P1 decisions:** use B, including after a listed-root response
   raises the claim and play continues. The saved response table is used at
   most once in a game.

The table columns follow [`action_list(r, k)`](../../scripts/run_cfr69_guarded_first_response.py):
`CALL`, then claims `r+1` through the last legal claim in increasing order.
The evaluator converts a table into its usual full action row and indexes
it by the two-claim public history and P1 hand. This assembly is implemented
by [`response_rows()` and `evaluate()`](../../scripts/run_cfr69_panel_extension_first_only.py)
and the first-response override in
[`BatchedOpeningRollout.run()`](../../scripts/benchmark_cfr69_opening_rollouts.py).

The words *guarded LP* describe **how the tables were constructed**, not a
runtime opponent choice. The original 100 tables used a seven-option P2
continuation menu; the added 100 used B, J, always-call, and a first-only
depth-one responder. Each local LP constrained its estimated entered-game
P2 value, for each P2 hand in that menu, against a B-response reference.
The guarantee is limited to those estimated menu values; it is not an exact
full-game exploitability bound.

## Measured whole-game scores

In the saved evaluation, P1 with this 200-root policy won **52.3085% against
J** and **49.2557% against B**. A corrected fresh depth-one P2 responder
scores **41.9388% P1 wins** [41.8665, 42.0111] on 64 × 16,384 games. The old
49.7467% depth-one score, and the corresponding 100-root score, are
withdrawn: batched lookahead bypassed saved P1 response rows. Fixed-opponent
scores are unaffected. The [experiment report](../experiments/69_claim/2026-10-21_00-56-00_69_claim_panel200_first_only_lp.md)
records the correction; the corrected raw score is under
`artifacts/cfr69_corrected_d1_guarded200_20261021/` on the running VM.

The continuation-value arrays, opponent menu policies, and LP work files are
training artifacts. They are not needed to play this fixed policy.
