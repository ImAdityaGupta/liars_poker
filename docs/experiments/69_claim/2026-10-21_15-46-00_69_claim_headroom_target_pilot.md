# Headroom-target guarded LP pilot

## Question

The ordinary guarded LP maximizes a weighted average of P1's entered-game
payoff, subject to the saved B-reference guard for every P2 hand. It may
concentrate gains on hands where improvement is cheap. This pilot asks whether
rewarding progress toward a separate target for each P2 hand produces a more
robust first response, while retaining that guard.

## Construction

At a root `(c, r)`, P1 opens with P22, P2 raises to `r`, and P1 chooses a
response by hand. After that response P1 follows B. The leaf payoff table uses
the saved columns for B, J, always-call, and R0–R22. For each P2 hand `y`,
`v_y(p)` is P1's conditional payoff if P2 chooses the worst available menu
option separately after each observed response action. The guard is
`g_y(p) = v_y(p) - v_y(B) >= -1e-6` for every hand with positive reach.

We solve a one-hand oracle LP for each `y` to estimate its attainable gain
`H_y`. A small floor `tau=0.02` defines available headroom
`max(H_y - tau, 0)`. We calibrate one common `alpha` at each root to the
reach-weighted median ratio of the ordinary LP's gain to available headroom;
the target is `T_y = alpha * max(H_y - tau, 0)`. The test LP maximizes an
equal blend of ordinary entered-game value and the reach-weighted capped
gain `min(max(g_y, 0), T_y)`, subject to the same per-hand guard. The capped
gain is represented with auxiliary LP variables. Both LPs optimize over the
same stored payoff columns; this changes the objective, not the continuation
data.

The one-hand oracle can give a very large `H_y` because it optimizes for one
P2 hand without regard for others. Directly using `alpha=0.5` made the target
essentially inactive on the first two pilot roots. Calibration makes the
cap relevant and is therefore the version tested across roots.

On the first completed full-menu roots, all 126 P2 hands had oracle
`H_y > 0.02`, so the chosen floor did not exclude any hand there. The
experiment mainly tests the capped-gain objective, not noise-floor pruning.

## Small-root check

With R22 held out from the solve, the calibrated target shifted mean action
probability by 0.10–0.13 total variation on the first two inspected roots.
It increased weighted capped-gain coverage but slightly lowered ordinary
weighted entered value. Held-out R22 results were mixed: one root's worst
per-hand shortfall improved, while another worsened slightly. This is enough
to justify a whole-game test, but does not establish a stronger policy.

## Whole-game test

The independent 5090 side job changes the 25 highest-reach roots of P23 and
retains P23's ordinary guarded-LP response on the other 75 roots. It uses the
full 26-option P23 menu, including R22. The playable composite remains P22
at the opening and B after the selected first response; other response roots
also use B. Its score will be compared with ordinary P23 against each
policy's **own fresh full-game depth-one responder**, using the same paired
deal seeds. The saved P23 score and new score each have 16 replicates of
8,192 games. We report the P1 win difference and a paired replicate interval.

The main guarded-LP training resumed from 60/100 P23 roots after one HiGHS
root hit the original 900-second limit. The resume uses `highs-ipm` and a
3,600-second per-root limit; it did not recompute completed roots. The target
job uses three CPU-limited workers and waits for its ordinary P23 policy files.
The evaluation job waits for both sets of files. Neither side job changes the
trainer's policy or continuation columns.

At 16:28 UTC the main LP was at 96/100 roots with no new failure. Its only
remaining original worker was actively solving panel index 63 `(0,4)`; the
other missing roots were indexes 75 `(0,7)`, 87 `(1,2)`, and 99 `(3,6)` queued
behind it in the same shard. Three one-root workers were launched for those
independent roots with the same `highs-ipm` settings. The original worker
skips each policy file once saved, so no trainer restart or solver change was
needed.

At 17:07 UTC, those three tail roots had finished, but the last root `(0,4)`
hit the 3,600-second `highs-ipm` limit. P23 remains at 99/100 and its main
process stopped with a recorded solver error; the 99 saved policies are intact.
An isolated `highs-ds` solve of `(0,4)` is running with a 7,200-second limit
and writes to `_ds` files. A VM-side recovery watcher will promote those files
only after the worker's per-hand guard check and saved metadata succeed, then
resume the main trainer. The target side job finished all 25 roots and its
whole-game evaluation is waiting for the P23 summary.

At 16:00 UTC, four target roots were complete and three other target LPs had
run far longer than the comparable ordinary LPs. The side shards were
restarted with `highs-ipm` and a 3,600-second LP limit. Completed root files
were retained and skipped on restart; the main trainer was not restarted.

An optional early whole-game check using only six completed roots was stopped
after its first 8,192-game replicate took more than five minutes. With B at
the other 94 first-response roots, this composite was too slow to be a useful
quick check. No score was reported from it. The planned 100-root composite
evaluation remains queued.

VM artifacts: `artifacts/cfr69_headroom_top25_20261021/`, with per-root
`target_policy.npy`, `headroom.npy`, and `summary.json`; then
`response_rows.npz`, `manifest.json`, and `evaluation.json` after scoring.

Implementation: `scripts/pilot_cfr69_headroom_target.py`,
`scripts/run_cfr69_headroom_top_panel.py`, and
`scripts/evaluate_cfr69_headroom_top25.py`.

## Interpretation limit

The per-hand guard is only as accurate as the sampled continuation payoff
columns and only covers the frozen menu. The one-hand oracle sets a target,
not an attainable simultaneous improvement for all P2 hands. The fresh D1
whole-game evaluation is the decisive check for this pilot.

## Fast GPU fallback for the final root

The stalled `(0,4)` root did finish with `highs-ds`: 602.5 seconds, optimal
status, and the same stored 26-option menu. The recovery watcher resumed the
main trainer from that saved root. To see whether this could be made much
cheaper, I also ran the existing root-gadget CFR+ implementation on the 5090
as an isolated candidate; it did not overwrite the LP policy.

| Solve | Runtime | P1 gain over B at this root | Worst P2-hand change vs B | Mean TV from B |
|---|---:|---:|---:|---:|
| Guarded LP, HiGHS dual simplex | 602.5 s | 5.67 percentage points | -0.00010 percentage points | 0.439 |
| GPU root-gadget CFR+, 500 iterations | 1.05 s | 1.62 percentage points | -0.00010 percentage points | 0.256 |
| GPU root-gadget CFR+, 5,000 iterations | 6.72 s | 1.63 percentage points | -0.00010 percentage points | 0.268 |

The CFR+ policies pass the saved-menu per-P2-hand comparison after mixing a
small amount back toward B; there are no shortfalls larger than `1e-5` in the
stored payoff units. Increasing iterations tenfold barely changes the value.
Its root gadget's mean entry probability is near zero, so this is not
converging toward the LP response on this example. The GPU route is a useful
fast diagnostic, but this test does not support replacing the LP: it gave up
about 4.0 percentage points of the LP's local guarded gain. These are
root-local values under the frozen menu, not whole-game win rates.

Artifacts are on the 5090 under
`artifacts/cfr69_guarded_lp_from_p22_20261021/gpu_root63/` and
`gpu_root63_5000/`; the comparison against B and the completed LP policy is
in `gpu_root63/comparison.json`.

## Solver change for ongoing meta-iterations

P24 initially started with `highs-ipm` and had saved zero roots after several
minutes. Since the isolated final root solved to optimality with dual simplex
in about ten minutes, the run was restarted from the completed P23 checkpoint
using `CFR69_LP_METHOD=highs-ds`. The first 15 P24 roots were then solved with
dual simplex; sampled root wall times were about 140-240 seconds. The VM has
192 CPUs and 75 GiB available memory at that point, so concurrency was raised
from 12 to 20 workers. All 15 completed roots were retained; unfinished solves
were restarted. The 20-worker run was at 15/100 shortly after restart, so the
throughput improvement was not yet measured. At 17:36 UTC, it had reached
23/100: eight additional roots in 3m48s. The workers used about 3.5 GiB RSS
each, leaving 48 GiB available; the VM's load average was 39 on 192 CPUs.
Later iterations inherit dual simplex and 20 workers. The live dashboard
reports root count; each root's `lp_Pxx.json` records the actual HiGHS method
and solve time.
