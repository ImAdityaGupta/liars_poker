# Mu continuation port and bounded multi-machine benchmarks

## Scope

User authorized two additional machines and a bounded tuned comparison using the current rho workload. Keep the existing 5090 rho run running; use its production data as the reference rather than launching another benchmark there. Port mu to the newer continuation machinery. Features, V weakening and continuous nested solving remain on hold.

## Initial rental selection

| Role | Offer | GPU | Host allocation | Disk | Listed total hourly rate |
| --- | --- | --- | --- | --- | --- |
| Cheap evaluation/column worker | 48414826 | RTX 3090, 24 GB | 16 CPU threads, 64 GB RAM | 100 GB | $0.30778 |
| Higher-end compute candidate | 51063970 | RTX 6000D, about 84 GB | 48 CPU threads, 97 GB RAM | 150 GB | $1.39222 |

These are actual rented rates. The initial $0.19578/hour 3090 offer disappeared before rental and created no instance. Initial selection ceilings were $0.35/hour and $1.50/hour respectively, excluding transfer traffic. Rented instances will not be destroyed or stopped without user permission. Benchmark processes are bounded and stop when their queue finishes.

- 3090: instance **57851016**, direct SSH `222.230.13.166:55164`.
- 6000D: instance **57850939**, direct SSH `93.91.156.93:44060`.
- Existing 5090: instance **55757575**, **$0.53778/hour**, production rho unchanged.
- Both new machines use `/root/liars_poker`, `/venv/main/bin/python`, PyTorch `2.14.1+cu132` and CUDA 13.2. Native kernels were compiled on each host. CPU allocations above are rented effective threads, not all CPUs visible through `lscpu`.
- Inputs are the same 392 MiB frozen bundle, transferred directly from the 5090 and SHA-256 verified. Hash: `c3b5229ffc2cc2e1d3e0e9f0e3b6e27fa470d33669738c2aa78b42ffe3b968d8`.

## Fair comparison and tuning budget

Use frozen S at hybrid update 13,500, the same full receding D1(S), 16 replicates, FP32 inference and the existing public-history/hand-pair distribution. Compare independent fixed neural columns separately from D1 columns. Preserve responder identity and payoff signs.

Tune on a short stratified rho panel: worker count first, then histories per task and responder inference-fetch size. Include higher settings when memory allows, stopping escalation on out-of-memory or clear throughput regression. Validate the winner on a larger panel and a bounded whole-game evaluation. Aim for roughly 10–15 minutes of benchmark GPU work per machine, excluding image boot and transfers; avoid long Cartesian sweeps.

Report end-to-end time, worker compute time, initialization overhead, histories/s, estimated compute dollars per complete column, memory and transfer costs. A small panel's extrapolation is not a promised full-column runtime. Read comparable individual-root timing records from the existing 5090 production run where possible; report workload-distribution differences instead of pretending that its early-prefix average is a matched benchmark.

## Mu port

Generalize the newer four-claim builder to a three-claim cut with P1 as defender and P2 as responder. Preserve P1 payoff convention. Reuse first-CALL pruning, native responder scoring, native history grouping, cached defender probabilities, GPU random draws and dynamically assigned worker tasks.

Mu's complete table remains 52,394 public histories × 14,160 compatible ordered hand pairs, with P1's frozen suffix following the cut. Return M-compatible dense float16 columns initially. Do not import rho's P1-responder payoff sign or its four-claim indexing into mu. Validate early P1 table reach calculations and native responder choices against an independent existing implementation, then compare same-draw rollout payoffs and table row coverage.

## Results

The three-claim port is implemented in `scripts/benchmark_cfr69_p2_four_claim.py` with `--defender-seat 0`; its default remains the rho four-claim/P2-defender path. Mu columns use dense `values.npy` with the existing M-compatible hand-pair ordering. This is the continuation builder port, not a launch of a new mu meta loop.

Independent checks passed on both GPUs: 882 responder choices across seven histories, range comparisons through seven claims, and 20,480 matched rollout trajectories across five roots. Maximum payoff disagreement was 0.000008; the final-claim forced-call payoff matched exactly. The new check initially called a method on the wrong reference class; this verification-script error was corrected before any timing trial. It did not affect production rho.

Timing records live on each worker under `artifacts/cfr69_machine_benchmark/`. `status.json` names the trial, `records.json` records tuning results, and `complete.json` contains confirmation and evaluation measurements. Small evidence archives have been copied and extracted locally under `artifacts/cfr69_machine_bench_20261026/{3090,6000d}/`. Tuning is complete; no full continuation column or new meta loop was launched by this benchmark.

The expanded mu check also passed against fixed B, J and full S. **Full S needs special handling:** the three-claim cut is before P2's second decision, so `--opponent-snapshot` preserves S's exported second-decision table at that boundary, then uses its neural continuation. Merely passing S's neural directory would define a different opponent. This adds 24,576 matched test trajectories per GPU; the largest payoff discrepancy across these fixed-policy comparisons was 0.0000224. Both generated mu tables have shape `(256, 14160)`, all finite, within [-1,1].

### Tuned results

Worker sweeps were 2/4/8/12 on the 3090 and 4/8/16/24 on the 6000D. At the selected worker count, task sizes 16/32/64/128 and inference fetch sizes 256/512/1024 were compared. These are bounded sequential sweeps, not an exhaustive Cartesian search. All column trials used the same frozen policies, 16 replicates, seed and FP32 settings. Cross-GPU near-ties can change a tiny fraction of D1 choices; active-pair fractions on the larger balanced panel were 0.07256535 versus 0.07256415.

| Measurement | RTX 3090 | RTX 6000D |
| --- | ---: | ---: |
| Hourly rental | $0.30778 | $1.39222 |
| Selected workers / histories per task / fetch | 8 / 32 / 512 | 8 / 16 / 512 |
| 4,096 stratified rho D1 histories, worker compute | 91.68 s | 46.37 s |
| Same trial, complete subprocess time | 96.96 s | 52.36 s |
| Stratified throughput, excluding initialization | 44.67 histories/s | 88.33 histories/s |
| 512 fixed-B-versus-S histories, worker compute | 14.71 s | 8.17 s |
| 256 mu D1 histories, worker compute | 17.01 s | 10.55 s |
| 16,384 fresh-D1 whole games, batch 8,192 | 3.99 s | 3.87 s |
| Same evaluation including loading/process startup | 5.87 s | 6.18 s |

The initial bounded queues took **10.97 minutes** on the 3090 and **6.90 minutes** on the 6000D, excluding installation/transfers. Two short follow-ups then completed the interrupted matched panel and checked high concurrency on a larger panel. On the 6000D, 24 workers took **53.35 s builder wall time** on 4,096 stratified histories, versus **49.80 s with eight**. More concurrency did not rescue the expensive candidate.

On the larger balanced panel, simple compute-only D1 column extrapolations, excluding initialization, are **5.38 hours / $1.65** for the 3090 and **2.72 hours / $3.78** for the 6000D. These are small-panel extrapolations, not measured complete-column durations; they exclude storage growth, transfer, and fixed-column/CFR/evaluation work. S is a different continuation policy from historical B, so historical M/R timings should not be substituted for these measurements.

### Matched comparison with the running 5090

Use the same **2,048 histories, indices 65,536 through 67,583**, and the same block-completion-timestamp method on all three machines. This window finished before the 3090's timeout/resume, so it contains no resume gap.

| Machine | Approximate histories/s | Relative speed | Relative compute cost per history |
| --- | ---: | ---: | ---: |
| Existing 5090 | 39.00 | 1.00 | 1.00 |
| New 3090 | 18.01 | 0.46 | 1.24 |
| New 6000D | 37.26 | 0.96 | 2.71 |

Completion timestamps are approximate: blocks overlap in worker queues, the 6000D uses 16-history blocks rather than 32, and its caches start cold while the production run is already warm. Nevertheless, these data do not support paying 2.59 times the 5090's hourly price for this 6000D. The 3090 is a reasonable evaluation worker; on this continuation window it is not cheaper per completed history than the existing 5090.

The full 4,096-history matched trial on the 3090 reached its 180-second cap with **3,616 roots saved**. Its remaining **480 roots** finished using the existing compact-column resume path in **21.65 s builder time**. No completed blocks were lost. The original `complete.json` intentionally retains the timeout record; `d1_production_window_resume.log` and the column's final `metrics.json` record recovery. Do not use that resumed segment's full-column extrapolation as a whole-column estimate.

### Recommendation and current state

1. Keep the existing 5090 as the main continuation/CFR machine. It ran uninterrupted throughout this work and had reached **274,272 / 864,501** rho histories at the final production check.
2. Use the 3090 for evaluation, preferably large batches. Its best tested evaluation rate is roughly 4,100 games/s, essentially the same as the 6000D at one fifth of the compute cost for this evaluation. A permanent evaluation service was not installed in this benchmark task.
3. Do not select this 6000D as an additional column machine on these results. Another competitively priced 5090 is the more plausible next compute rental, though this experiment has not measured another host.
4. Both benchmark processes finished. The user subsequently explicitly approved stopping the 3090 and 6000D; **both now report `exited`**. Their disks and local result archives remain. No instances or experiment artifacts were deleted.

### Using the mu builder

Use `scripts/benchmark_cfr69_p2_four_claim.py --defender-seat 0 --count 52394`, with the desired suffix in `--blueprint`, a full M/hybrid P1 prefix in `--snapshot`, `--opponent d1`, and the tuned worker/batch settings. Output is the M-compatible dense `values.npy`; each new full D1 column needs about **1.38 GiB**. The current dense path starts a fresh file, so use a fresh output directory; it does not yet provide the compact rho path's interrupted-build recovery. Fixed B/J opponents use `--opponent-policy`; full S additionally uses `--opponent-snapshot artifacts/cfr69_rho_meta_20261026/seed_s`.

The port is deployed and checked on the two benchmark workers. It is deliberately not hot-copied over the active 5090 builder. The next mu launch can deploy it when its process boundary is clear.

### Existing 5090 reference

Reading existing block completion timestamps (no new GPU work) gave:

| Consecutive global history indices | Histories | Approximate steady throughput |
| --- | ---: | ---: |
| 65,536 through 69,631 | 4,096 | 49.33 histories/s |
| 131,072 through 135,167 | 4,096 | 258.88 histories/s |

The first window is reproduced on the new machines. Completion windows have queue-boundary overlap and are approximate. The fivefold variation between two windows also shows why comparing a stratified pilot with the production run's current cumulative average would be misleading. Production reached 205,760/864,501 histories at 4,235 seconds during these checks.

## Follow-up: a second 5090 and parallelization

The user authorized one more 5090 test and rejected a dedicated evaluation machine as unnecessary. Offer 51088733 (7950X/128 GB, $0.84167/hour) became unavailable before rental; no instance was created. Rented offer 51219205 as instance **57856782**: RTX 5090, Ryzen 9950X, 32 allocated threads, about 190 GB RAM, 150 GB disk, **$0.92167/hour**. This price is **1.714 times** the original 5090's price, so it needs that much throughput to equal its compute cost per history. The user highlighted the premium; only the short benchmark is authorized by the current execution plan, with long allocation pending the results/discussion.

Use the same rho workload and correctness checks, a reduced 4/8/16-worker sweep, 16/32/64 histories per task, and 512/1024 fetch sizes, then the 4,096-history balanced confirmation and the existing production window. Skip repeated evaluation and fixed-column sweeps. Leave the original rho process running.

**Completed result:** the bounded queue took **243.24 seconds (4.05 minutes)**. Checks passed. Selected configuration: eight workers, 32 histories/task, fetch 512. The 4,096-history balanced confirmation took 43.65 seconds after worker initialization (47.24 seconds including process startup). The 4,096-history consecutive window took 87.06 seconds after initialization. For the identical 2,048-history timestamp comparison, the new machine achieved **39.15 histories/s**, versus **39.00 on the original**: effectively equal speed for **71% higher hourly cost**. The extra CPU/RAM did not earn its price on this workload. Small evidence archive: `artifacts/cfr69_machine_bench_20261026/5090_records.tar.gz`.

**Operational lesson:** the user correctly noted roughly 23 minutes of total turnaround. Four minutes of GPU benchmarking did not satisfy the intended quick turnaround: offer searches, a failed rental, image startup, transfer, verification and bookkeeping dominated. Future comparisons should use a preselected price ceiling, a reusable worker image/input bundle, and one bounded acceptance test; report total readiness time alongside GPU time. Do not expand a quick hardware decision into another broad tuning exercise.

The user subsequently explicitly authorized destroying all three benchmark instances while protecting the original trainer. **57851016, 57850939 and 57856782 are now destroyed and absent from the verified Vast listing.** The first destroy requests omitted the CLI confirmation flag and did not execute; they were corrected with `--yes` and checked via a fresh instance listing. No long mu/column job was launched on the expensive 5090. The original **55757575** remained running.

### Lower-cost follow-up

The user confirmed **150 GB disk is appropriate** and authorized trying a cheaper machine with comparable throughput. Rented **57859537**, offer **52401710**: RTX 5090, Ryzen 5950X, 32 effective CPU threads, 64 GB RAM, 150 GB disk, **$0.56167/hour** (4.44% above the original's $0.53778/hour). This is a price/throughput acceptance check, not a new research experiment. Reuse the validated input bundle and batch settings; compare four/eight workers, then a 2,048-history stratified panel and the existing 2,048-history production window. Skip extra evaluation and fixed-column sweeps. Result pending startup and bounded check.

### Recommended two-machine organization

**Cheap 5090 acceptance result:** instance 57859537 passed the correctness checks
and completed the bounded benchmark in **142.43 seconds**. Provisioning, input
transfer, setup and result collection took **591.32 seconds** altogether. Eight
workers beat four on the short tuning panel; retain 32 histories per task and
fetch size 512. The 2,048-history stratified confirmation took 23.39 seconds of
worker compute. On the matched production window, the completion-timestamp
method gives **36.92 histories/s**, compared with **39.00** on the original:
5.3% slower, 4.4% higher hourly price, approximately **10.3% higher cost per
history**. These are short-window estimates, not complete-column measurements.
This is sufficiently comparable to recommend it as the second loop worker.
Evidence is saved in `artifacts/cfr69_machine_bench_20261026/value5090/`, including
`complete.json`, `matched_window_2048.json` and `records.tar.gz`.

No mu training has started. The original trainer remained untouched; its first
rho D1(S2) column reached all **864,501 histories** and it entered the
optimized-early diagnostic while this test completed.

- **Steady state: one full rho loop and one full mu loop.** They use separate frozen suffixes/menus and can progress independently. Keep the accumulated continuation columns, CFR state and evaluation on each owner machine. Neither series needs to wait for the other's newest policy.
- **Startup option: build independent initial rho columns in parallel.** B/J/S columns are available immediately and can overlap the current D1(S) column. This shortens time to the first rho solve if that is the priority, but their results must be transferred and verified before the solve consumes them.
- **Within one later meta iteration:** normally only one new D1 column is needed. Splitting that column by disjoint global history blocks can accelerate one series, but needs partition manifests, hashes, coverage checks and merging. The existing block format and per-history seeds support this; a cross-machine dispatcher is not yet implemented. Static blocks have unequal costs, so a useful implementation should dispatch many chunks dynamically rather than half the index range to each host.
- **Do not routinely move dense columns between machines.** A rho dense column is about 22.8 GiB before compression; at 50 MiB/s that is approximately 7.8 minutes per uncompressed column, versus roughly 28 seconds for a 1.38 GiB mu column. Actual transfer speed and compression matter. Dedicated loop owners avoid this recurring cost.
- **Evaluation stays with its loop.** A few seconds of inference does not justify an idle third GPU or the orchestration needed to keep its policy files synchronized.

Mu's three-claim table and rho's four-claim table are not interchangeable: the cut, seat being improved and opponent continuation differ. Sharing the frozen neural weights is straightforward; sharing value columns requires proving the exact matchup and boundary agree.

### Proposed mu baseline and menu (for discussion before launch)

Freeze S at hybrid snapshot 13,500. Mu learns P1's first two decisions and follows
S1 thereafter. Proposed initial P2 continuation menu: **B2, J2, full S2, exact
CALL, and full receding D1(S1)**. Full S2 must retain its second-decision table
at the three-claim boundary, as checked above.

Build the D1(S1) column first, against the complete frozen hybrid P1 policy.
Keeping that P1 prefix fixed, optimize P2's first response using the column and
then follow frozen D1(S1). This is a one-player backward-induction problem,
already illustrated by `scripts/audit_cfr69_m09_early_p2_r9.py`; it does not need
another CFR training run. Replay the resulting attacker on fresh whole games
and report **P1 win rate with a confidence interval**, separately from the
in-table optimization prediction. This establishes S1's optimized-early plus
own-D1 baseline and reuses the same column in mu01's training menu.

Subsequent iterations add D1(mu_i), compute its continuation column against the
unchanged S1 suffix, measure mu_i with optimized early play plus that own frozen
responder, and reuse the column to train mu_(i+1). Existing columns remain valid
because P1's suffix is fixed. Fixed-opponent scores and ordinary D1 scores remain
secondary diagnostics. Historical M10+B scores require their own B-suffix data;
an S-suffix column cannot silently replace those values.
