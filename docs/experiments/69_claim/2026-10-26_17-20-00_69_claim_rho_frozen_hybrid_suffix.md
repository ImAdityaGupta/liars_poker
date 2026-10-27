# Rho: two learned P2 decisions with a frozen hybrid suffix

**27 October storage recovery:** Initial B/J/S and D1(S) continuation columns
completed, but rho01's CFR stage waited with **4.18 GiB free** against an
**8.36 GiB** launch requirement. With explicit approval, only **18 intermediate
solver checkpoints** were deleted: M01-M09 and Q01-Q08 plus Q smoke. This freed
**8.66 GiB**, bringing free space to **12.85 GiB**. Playable snapshots, logs,
M10/Q09 checkpoints and all rho inputs were preserved. The existing runner
automatically launched rho01's **2,000-update** solve, initially loading its
saved columns; no duplicate runner or settings change. Exact audit:
`approved_mq_checkpoint_cleanup_20261027.json` in the run directory, copied locally
under `artifacts/cfr69_rho_maintenance_20261027/`.

## Question and hypothesis

Can reoptimizing P2's early decisions around the learned hybrid continuation improve on R06, whose early decisions were optimized around B?

The direct D1 scores of the hybrid are insufficient to establish this. Our primary evaluation optimizes P1's first two decisions, then follows a full receding depth-one responder built against the particular target. This also evaluates the frozen hybrid before changing its early play.

## Frozen policy and status

- **S:** hybrid average-policy snapshot **13,500**, after all eight scheduled evaluation cells finished.
- Source on the 5090: `artifacts/cfr69_hybrid_both_20261026/snapshots/00013500i`.
- Hybrid training checkpointed and paused at **13,514**. Its PAUSE file remains; rho uses the same GPU.
- Rho artifacts: `artifacts/cfr69_rho_meta_20261026`.
- Dashboard: **http://localhost:18801**.
- **Launched:** the full `column_d1_s` build is running with eight workers. An initial check recorded **160 / 864,501 histories**, **94% GPU utilization** and approximately **13 GiB VRAM**. These startup figures are not a full-column ETA.
- User-approved cleanup removed Q01–Q09 `values.npy` continuation payloads and old hybrid snapshots, retaining 10,500/12,500/13,500, all evaluation records and the latest resumable hybrid checkpoint. Removed logical size: **21.53 GiB**; free space settled at approximately **24 GiB** after deletion. The precise deletion manifest is `approved_cleanup.json` in the rho run directory. Q playable policies and optimized attackers remain.

`frozen_s.json` pins source hashes and the completed original evaluation. `seed_s/` exports S's P2 early tables into the existing R playable format. Its metadata names the frozen continuation network explicitly. The adapter includes the original sparse table fallback, so it represents the complete S policy rather than only its changed rows.

## Policy and leaf boundary

The public tree contains four raises `(c, r, a, b)`. P2 learns its decisions after `c` and after `(c, r, a)`. A call ends the game with its exact payoff. After four raises, P1 is about to take its third decision; P2 uses frozen **S2** at every subsequent turn.

At that boundary P1 chooses an opponent-menu continuation at its own information set. Initial options are:

1. B1;
2. J1;
3. S1;
4. exact CALL;
5. full receding D1(S).

S1 means S's frozen neural continuation from P1's third decision onward; the hybrid early P1 tables are not invoked after this boundary. Each newly trained rho policy contributes another full receding D1 continuation. No later opponent decisions are replaced by B, and P2's continuation stays S2 throughout the series.

## Execution order

1. Build the full four-claim **D1(S) versus S2** column, using the complete S P2 policy to calculate the responder's ranges and decisions.
2. Hold S's original P2 tables fixed. Optimize P1's first two decisions by backward optimization using that column. Replay on **65,536 independent deals**.
3. Build the three dense B1/J1/S1 continuation columns against S2. CALL requires no rollouts or stored column.
4. Solve rho01's early game with CFR+ using all five options.
5. Evaluate rho01 against B, J, M02+B, M10+B and its own fresh D1. Score intermediate CFR+ snapshots as supporting diagnostics.
6. Build D1(rho01)'s continuation column, optimize its early attack and independently evaluate.
7. Add that column and solve rho02. Repeat, reusing every earlier column.

The first expensive column serves both the S baseline diagnostic and rho01 training. Building only B/J/S/CALL columns would **not** yield the optimized-own-D1 diagnostic for S.

## Schedule and efficiency

| Component | Setting |
| --- | --- |
| Public histories per complete column | 864,501 |
| Rollouts per compatible hand pair | 16 |
| Column workers | 8, with a shared task queue |
| Histories per worker task | 32 |
| Responder inference fetch batch | 512 |
| Random draws | GPU |
| D1 column path | Cached defender inference, compact deterministic-first-call storage |
| Fixed neural columns | Deduplicate identical history/private-hand inference inputs |
| CFR+ updates | 2,000 per meta iteration |
| Deals per update, updates 1–1,000 | 2 × 32,768 |
| Deals per update, updates 1,001–2,000 | 3 × 32,768 |
| Policy snapshots | Every 500 updates |
| Final fixed-policy / own-D1 evaluation | 65,536 games per opponent |
| Intermediate own-D1 evaluation | 16,384 games per snapshot |
| Optimized-early own-D1 replay | 65,536 games |

Three dense columns require roughly **68.4 GiB host RAM when expanded**. The VM has sufficient RAM; compressed disk storage is the immediate constraint. Compact D1 columns save exact first-CALL rows implicitly. The native gather accepts three dense columns without rebuilding the kernel.

The runner checks available space at stage boundaries and waits when it is insufficient. It does not delete artifacts. `STOP_AFTER_STAGE` requests a stop after the current stage. Column blocks are resumable with identity/hash checks; CFR+ uses a rolling checkpoint. A separate manifest pins the exact continuation menu for each solve and prevents resuming a same-width but different menu.

## Correctness checks and limitations

Completed frozen-policy adapter checks:

- Exact action probabilities on sampled public histories at depths 1, 3, 5, 7 and 11: maximum difference **0**.
- Exact responder ranges: maximum difference **0**.
- **2,016** matching responder choices across opening and later histories.
- Paired whole-game D1 comparison: maximum numerical difference **5.96e-8**.
- Whole-game parity against B, J and S.
- Separate verification of the column builder's P1 opponent network and P2 S2 network.

Expanded three-dense-column storage and CFR+ updates are checked against the existing independent recursive update oracle, including cached and direct paths, CALL and compact responder options. Real 69-claim rollouts compare optimized and reference paths. For deduplicated neural inference, every probability vector can be compared on identical states; rare CDF-boundary trajectory differences from floating-point GEMM batch shapes are reported separately and must have negligible aggregate error. The probability check is stricter evidence than treating every sampled path as numerically identical.

**All launch checks passed.** The three-column direct/cached update oracle agreed within floating-point tolerance. Real rollout maximum payoff differences were B **6.77e-6**, S **1.98e-5**, and D1 **8.79e-6**. J had one rare sampled-path difference: maximum **3.09e-4**, mean **3.87e-7**, affecting **1 / 14,160** hand-pair entries above the ordinary replay tolerance at that history. Direct probability vectors agreed within the stated floating-point tolerances; this is documented rather than presented as bitwise rollout equality.

The production-shaped pilot used 256 stratified histories, eight workers, task size 32 and 16 replicates. It completed in **12.87 seconds**, including worker startup. Its naive full-column extrapolation is not a reliable ETA; the real run processes all histories and will supply sustained throughput. No further pilot blocks the run.

The dashboard is exercised with actual served HTML/API data and a completed-score fixture, checking DOM references, charts, numerical scores and CIs. Detailed smoke results are recorded in `checks.json`, `smoke_passed.json` and the bounded-check logs.

All reported confidence intervals describe evaluation sampling error. They do not cover continuation-table noise, optimization error or attacker incompleteness. No score here is exact exploitability.

## Reference and interpretation

Historical R06 P2 win rate against optimized early play + its own frozen D1:

**47.8048% [47.4680%, 48.1417%]**, 65,536 games.

The dashboard shows this as a historical reference, not a paired experiment. The first S result tests whether the hybrid's apparent direct-D1 improvement survives a stronger opening attacker. Subsequent rho results test whether early reoptimization helps with S2 fixed. Improvements against B/J/M10 alone will not establish lower exploitability.

The control evaluator explicitly uses B for the B and M+B opponents. Passing S as the defender continuation must not silently turn those controls into S or M+S.

## Implementation

- `scripts/prepare_cfr69_rho.py`: frozen-S export, hashes and independent policy/responder parity.
- `scripts/run_cfr69_rho_meta.py`: continuous stage orchestration and disk gates.
- `scripts/run_cfr69_r_solve.py`: reused R solver with explicit dense/responder menu manifest.
- `scripts/check_cfr69_rho_pipeline.py`: storage/update oracle and real rollout checks.
- `scripts/monitor_cfr69_rho.py`: read-only dashboard.
- `scripts/start_cfr69_rho.sh`: VM launcher.
- `scripts/tunnel_cfr69_rho_dashboard.ps1`: hidden local tunnel.

The core rollout, CFR+, replay and backward-optimization implementations are the existing R paths, extended to distinguish the frozen defender suffix from fixed opponent networks.

## Runtime check, 26 October evening

The user reported slower-than-expected progress. A read-only production check
found the runner healthy, all eight column workers active, and GPU utilization
98%. It was building the initial **B1 versus S2** column, not still building D1(S).

| Completed stage | Measured elapsed |
| --- | ---: |
| Full D1(S) column, 864,501 histories | 2 h 18 min |
| Optimized early attacker construction | 12 min 3 s |
| Independent optimized-attacker replay | 1 min 50 s |
| Remaining S whole-game controls | 27 s |

B's column reached **279,200 / 864,501 (32.3%)** after **1.48 hours**. Recent
5/15/30-minute rates were **54.38 / 52.94 / 54.12 histories/s**. At those rates,
approximately **three hours remain for B alone**. Public-history costs change,
so this is a current-rate extrapolation, not a guaranteed finish time. J and S1
columns follow; their full durations are not measured yet.

The completed D1 column averaged 104.65 histories/s. Its first decision called
immediately on approximately **92.86% of compatible hand pairs**, averaged across
public histories. Those payoffs were exact and required no rollout. The fixed
policy path integrates call probabilities and samples conditional raises, keeping
trajectories until their remaining mass is below 1e-12. A small nonzero raise
probability can therefore still incur a continuation rollout. This explains why
fixed B can be more expensive than D1 despite avoiding responder search. It does
not establish that the implementation is optimal: fixed-policy trajectory work
is the next performance target, distinct from D1 scoring.

The earlier roughly 2–3-hour estimate described a D1 column, not this entire
four-column startup. That distinction was insufficiently clear. B/J/S are
one-time setup costs; subsequent rounds normally add one new D1 column, plus
CFR and evaluation. No run was paused or algorithm changed by this check.

The stronger hybrid baseline is now available: **S2 wins 45.0938%
[44.7904%, 45.3972%]** against optimized early play + own frozen D1, n=65,536.
Its in-table prediction was 44.6750%; the independent replay is the reported
score. Historical R06's corresponding score is 47.8048%, with the limitations
of a historical, unpaired comparison noted above.

## Status review, 27 October

The temporary two-decision fixed-target evaluation ended after M10 at the
user's request. Rho resumed on its original VM **55757575**, PID **1140224**,
from **380,352 / 864,501** saved B-column histories; advancement to **382,240**
was verified. No rho01 policy had been solved at this review: initial B/J/S
columns still precede it. The [M10 report](2026-10-26_22-14-19_69_claim_two_optimized_p2_decisions.md)
records the evaluation results and process handoff. Mu continues separately.

The S2 baseline above is now also cross-linked in the
[hybrid final-results report](2026-10-26_05-34-18_69_claim_fully_trainable_hybrid_cfr.md),
so the direct-D1 P2 improvement is not presented without its stronger-attacker
qualification. [Archived dashboard baseline evidence](../../data/experiment_monitor_review_20261027/rho_18801.json)
is saved locally. Dashboard: **http://localhost:18801**.
