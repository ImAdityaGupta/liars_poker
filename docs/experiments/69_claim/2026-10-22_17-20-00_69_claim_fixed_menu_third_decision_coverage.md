# Fixed-menu CFR+ at many P1 third decisions

**22 October 2026.** This follows the [three-root sparse-suffix pilot](2026-10-22_17-02-00_69_claim_alternating_sparse_suffix.md). The change is to stop generating a new P2 responder at every local root. The frozen opponent continuation menu is **B, J, immediate Call, and R7**. R7 is the full depth-one P2 responder built against M07 and added to M08's original training menu; M08 was the last trained opening/first-response policy, so there is no saved R8 from that run. The R7 source is `artifacts/cfr69_nested_meta_20261021/solve_m07/snapshot_02000/`.

M08's opening and first response stay fixed. At each selected four-claim public root, P1 chooses Call or a legal raise for each P1 hand; P1 then follows B. A local continuation payoff column is calculated separately for each frozen P2 option using batched rollouts. P1's Call payoff and an immediate P2 Call are exact. The root gadget's opt-out is calculated against the B response using the same menu. CFR+ chooses a response and P2's menu/entry strategy. The local candidate is checked on independent rollout draws and saved only if its sampled per-P2-hand guard margin is at least −0.002. This filter is **not** an exact whole-game safety guarantee.

## Why the earlier timing was misleading

The previous 1–2 minute root pilots included local responder generation and three continuation-value streams. Two fixed-menu timing checks now isolate those costs:

| Root | Training and held-out rollouts | 100 CFR+ updates | 500 CFR+ updates | Held-out guard at 100 / 500 |
|---|---:|---:|---:|---|
| `(10,17,21,56)` | 2 and 4 per leaf | 0.12 s | 0.54 s | both passed |
| `(9,10,21,30)` | 2 and 4 per leaf | 0.12 s | 0.54 s | failed / passed |

At the earlier root, the training B/J/R7 value columns took about 8.3 seconds in total and the held-out columns about 5.4 seconds. Loading models and constructing the frozen R7 responder added startup time. CFR+ is indeed cheap once the values exist; 500 updates are used in the coverage run because the extra 0.4 seconds avoided a clear 100-update guard failure in the earlier pilot. The number of rollout replicates is a speed/accuracy compromise, so a saved local response still needs whole-game evaluation.

## Unattended coverage run

The driver is [`run_cfr69_fixed_third_batch.py`](../../../scripts/run_cfr69_fixed_third_batch.py), launched by [`run_cfr69_fixed_third_overnight.sh`](../../../scripts/run_cfr69_fixed_third_overnight.sh). One process keeps B, J, and the frozen R7 responder loaded across roots. Root discovery samples 65,536 M08 games each against B and J and 8,192 against R7, then ranks distinct public roots by their combined observed reach. It is a priority queue, not an assumption that a handful of roots represents the whole suffix.

The run has a budget of **500 processed roots or eight hours**, whichever comes first, with four training and eight independent held-out rollouts per leaf and 500 CFR+ updates per root. Every accepted root saves its hand-indexed response. After each 100 processed roots and at the end, the driver freezes a playable sparse table and evaluates M08+B against M08 plus the table on 131,072 paired whole games each versus fixed B and J. The final snapshot additionally faces a newly constructed **whole-game** P2 depth-one responder for each policy, in eight 8,192-game replicates. That responder is for evaluation only and is not added to the local training menu.

There are `C(69,4) = 864,501` possible four-claim public histories, many of which are rarely reached. The relevant scale is the **fraction of third-decision reach covered by accepted responses** under B, J, and R7, plus the fresh-responder score. The run's root budget is intentionally much smaller than the full public-history count. If root costs rise, the eight-hour limit ends the run with a frozen and evaluated snapshot rather than continuing indefinitely.

### R7 first-reply optimization and resume

The R7 option chooses its first P2 reply from the public leaf history and P2 hand. The optimized rollout path computes this frozen choice once for each legal P1 raise and P2 hand at a root, stores it in a GPU table, and gathers from that table for both training and held-out rollouts. Deeper P2 choices still use R7's ordinary depth-one calculation. The direct and table paths produced **identical continuation-value arrays** on three roots with matched rollout seeds. A first implementation batched all leaf histories together and disagreed at one near-tied hand; computing one public leaf history at a time removed the discrepancy, so that implementation was not used in the batch.

| Public root | Direct R7 value time | Table preparation plus R7 value time | Speedup |
|---|---:|---:|---:|
| `(9,10,21,30)` | 10.55 s | 4.68 s | 2.25× |
| `(10,19,31,54)` | 3.06 s | 1.81 s | 1.69× |
| `(11,31,57,62)` | 0.94 s | 0.88 s | 1.07× |

These timings include both four-rollout training and eight-rollout held-out R7 columns. The original process was interrupted after root 110 and resumed from its saved status and root artifacts with the optimized code and the **500-root limit**. The independent 100-root snapshot had already completed and was preserved. The [benchmark script](../../../scripts/benchmark_cfr69_r7_first_reply.py) saves the matched comparison under `artifacts/cfr69_fixed_third_20261022/r7_first_reply_benchmark_per_history.json` on the VM. The restart command is in [`resume_cfr69_fixed_third_500.sh`](../../../scripts/resume_cfr69_fixed_third_500.sh).

At the first 100-root checkpoint, 83 responses were saved. In 131,072 paired games per fixed opponent, P1's win-rate change relative to M08+B was **+0.0120 percentage points versus B** (95% paired interval [+0.0026, +0.0214]) and **+0.0173 points versus J** ([+0.0045, +0.0301]). These are small fixed-opponent effects; the final fresh-depth-one result is needed to judge the objective of reducing exploitability.

The 100-root playable snapshot has also been copied to the laptop at `artifacts/cfr69_fixed_third_20261022/coverage_run/snapshots/roots_00100/`; the copied root and response arrays match the snapshot's recorded SHA-256 hashes. The matched R7 timing benchmark JSON is copied locally under `artifacts/cfr69_fixed_third_20261022/`.

The VM run directory is `artifacts/cfr69_fixed_third_20261022/coverage_run/`. The [dashboard](http://127.0.0.1:18792/) shows processed and saved roots, observed coverage, root timings, paired B/J scores with intervals, errors, and the final comparison against each policy's fresh depth-one responder. It is currently served on the laptop from the archived `status.json` and `final_evaluation/metrics.json`. If needed, restart it with `python scripts/monitor_cfr69_fixed_third.py --status artifacts/cfr69_fixed_third_20261022/coverage_run/status.json --port 18792`. The VM remains running after the budget ends.

## Final 500-root result

The run completed all **500** priority roots: **438** responses passed the held-out sampled guard, **62** were rejected, and there were **no processing errors**. Accepted roots account for 7.14% of all game trajectories against B, 5.98% against J, and 7.16% against R7 in the root-discovery samples. Conditional on reaching *any* P1 third decision, these are about **61%, 60%, and 79%** of the observed reach, respectively. This is reach coverage, not a guarantee that the replacement changes the chosen action on those trajectories.

| Opponent and evaluation | M08+B P1 win | M08+438-root suffix P1 win | Paired change, percentage points |
|---|---:|---:|---:|
| Fixed B, final independent draw (131,072 games) | 50.0674% | 50.0765% | +0.0092, 95% interval [−0.0041, +0.0225] |
| Fixed J, final independent draw (131,072 games) | 52.6239% | 52.6410% | +0.0171, 95% interval [+0.0021, +0.0320] |
| Each policy's own newly built whole-game depth-one responder (65,536 games per policy) | 48.7003% | 48.6804% | −0.0199; approximate paired-replicate 95% interval [−0.0985, +0.0588] |

The last row uses a **different freshly constructed responder for each P1 policy**. Its interval is calculated from the eight corresponding 8,192-game replicate payoff differences; it should be read as a rough comparison, not as an exact exploitability interval. At the 500-root checkpoint with a different fixed-opponent draw, the B gain was +0.0213 points [ +0.0085, +0.0340 ] and the J gain +0.0127 points [ −0.0028, +0.0282 ]. Thus the fixed-opponent changes are small and sensitive to evaluation draw. The fresh-responder result gives **no evidence of reduced depth-one exploitability**. The sampled local guard did not translate into measurable whole-game safety or improvement here.

The final playable snapshot is `artifacts/cfr69_fixed_third_20261022/coverage_run/snapshots/roots_00500/` and the evaluation is `artifacts/cfr69_fixed_third_20261022/coverage_run/final_evaluation/metrics.json`; both are copied to the laptop. The dashboard remains available while the VM is running.
