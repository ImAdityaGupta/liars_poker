# 69 claims: switch the first-response P-series to guarded LP

**Started 21 October 2026, 15:22 UTC** on RTX 5090 instance `55757575`.
The VM remains running. The old clean P-series worker was paused, while its
dashboard and saved artifacts were preserved. P22 is its last fully evaluated
policy. Its R22 continuation column is complete at all 100 roots; its partially
completed P23 root-gadget solve was not used in the new branch.

## Question and design

The root gadget stopped rewarding improvements when its virtual P2 opted out.
This branch asks whether a direct constrained LP can keep improving the P1
first response while maintaining the same menu-restricted B-reference guard.
It changes the local solver and objective; it does not yet use the proposed
per-P2-hand improvement target \(X_y\) or adjust generated R values.

The new run is `artifacts/cfr69_guarded_lp_from_p22_20261021/` on the VM.
It hard-links 4,700 immutable continuation columns and P1 policies from the
old run and copies P0–P22 summaries. The old run remains at
`artifacts/cfr69_guarded_first_response_clean_cheap_20261021/`. Both use P22
for P1's opening, change P1's first response at the balanced 100 public roots,
and follow B afterward. The first new policy is P23, solved with the full menu
`B, J, Call, R0–R22`. R0 is a full depth-one continuation; R1 onward make one
depth-one P2 choice after P1's resolved action, then use B. After each LP policy,
a fresh full-game depth-one responder scores it and supplies the next cheap
continuation column.

At each root, the LP maximizes the reach-weighted, worst-menu **entered-game**
P1 value. For every P2 hand separately, its constraint requires P2's estimated
best entered value to be no greater than against B's response, within `1e-6`.
This is a constraint on the sampled, finite-menu game, so the fresh whole-game
responder remains the relevant held-out check.

## Runtime and checks

A pre-switch pilot solved root `(10,11)` with 25 menu options in 93.6 seconds.
The P23 smoke solve of the same root with 26 options and capped CPU threads
took 106.7 seconds. It passed the in-table per-P2-hand guard check. Twelve
CPU subprocesses now solve disjoint roots concurrently; complete policies are
written atomically, so an interrupted root can be retried without recomputing
completed roots. The container memory limit is about 135 GiB; the smoke root
used about 3 GiB. The 100-root LP pass is expected to take tens of minutes,
depending on its hardest roots. No continuation rollouts were repeated for P23.

The active dashboard continues at **http://127.0.0.1:18787/** via the existing
laptop tunnel. It retains P0–P22 scores and will append P23 onward; mean gadget
entry is undefined for LP iterations. The VM's `status.json`, worker logs,
`lp_P*.json` per-root diagnostics, saved policies, and iteration summaries are
under the new run directory. The runner and launcher are
[`run_cfr69_guarded_first_response.py`](../../../scripts/run_cfr69_guarded_first_response.py),
[`solve_cfr69_guarded_lp_worker.py`](../../../scripts/solve_cfr69_guarded_lp_worker.py),
and [`start_cfr69_guarded_lp_from_p22.sh`](../../../scripts/start_cfr69_guarded_lp_from_p22.sh).

**21 October, P25 scheduler update:** P24's fixed 20-way sharding left one CPU
worker solving `(8,11)` while four more roots waited behind it in that worker's
shard. Dual simplex reached its one-hour time limit; an independent interior-point
solve completed that root, the four queued roots were solved separately, and P24
resumed from the saved files. From P25 onward, the LP scheduler gives each child
one root and starts the next unsolved root whenever a child finishes. It reports
`active_lp_jobs` and `queued_lp_roots` in `status.json`; completed root files are
still reused on restart. This keeps 20 jobs active while at least 20 roots remain.
Fewer than 20 remaining roots necessarily leave some slots idle because each LP
solve currently uses one CPU thread. A failed dual-simplex job is retried once
with HiGHS interior point, with its own root log; if that also fails, the run
reports an error rather than silently skipping the root.

The follow-up improvement-target idea is to define each P2 hand's estimated
headroom \(H_y\) over B and set \(T_y=\alpha\max(H_y-\tau_y,0)\), where
\(\tau_y\) is a noise floor. Retain the hard no-loss guard for every hand, but
reward progress toward \(T_y\) with a capped LP term \(t_y\leq g_y\),
\(t_y\leq T_y\), rather than requiring every positive target to be met. This
allows some hands to gain zero and avoids making the solve infeasible because
their gains conflict. An ordinary entered-game term can still reward gains
beyond the caps. Headroom and noise floors need independent estimation or
held-out checking because the same noisy table can inflate both.
