# Recovering the uniform-six solve and auditing the GPU comparison

## Problem and preserved state

The production solve has **432 committed updates**: 256 selection updates
across 16 growth stages, then 176 updates on the final uniform-six plus 10M
selected-edge tree. The durable record is about 285 MiB of upper-policy trace,
plus the frozen game, growth manifests and upper state. It is sufficient to
reconstruct the trained state, but it is **not a direct-load checkpoint**.

Recovery reconstructs each of 165 public-history partitions by replaying all
432 updates, retaining roughly 125 GiB of compressed regret state in RAM.
This design saved disk space at the expense of recovery time. The earlier
50–60-minute estimate did not represent the final expanded tree and trace.

The original recovery remains PID 74413 on instance 61054688. Small tests
briefly suspend that process without discarding RAM, and an independent
watchdog resumes it if the test wrapper fails. All tests use separate CUDA
processes. The production runtime is frozen and has not been changed by these
working-tree edits.

## Recovery optimisations under test

1. **Compact replay batches.** Live training combines children from many
   parent partitions. Replay handles one parent at a time, but was retaining
   the live path's full-capacity padding. For the fixed contraction kernel,
   row arithmetic is independent of the number of other rows. Using the next
   power of two above the actual batch removes unnecessary work.
2. **GPU early averages.** Recovery was copying early-policy averages back
   to the CPU after every update. A single partition's averages fit on GPU.
3. **Composite replay graphs.** Capture both half-passes, child state
   loading/saving, quantisation and parent updates for a fixed growth stage.
   Historical upper policies and iteration counters remain inputs. Graphs
   are rebuilt at growth/kernel transitions. This is experimental, with the
   original implementation retained as a fallback.

### Small numerical gates

Tests use 246 private hands, two parent partitions, three growth stages,
legacy-to-fixed kernel transition, fixed12 rounding, zero-reach updates and
early averages. Parent regrets, child regrets and early averages matched
**exactly** in all completed comparisons.

On the 40-claim test, warmed 32-update timings were:

| Parent | Existing replay | Compact batches | Composite graph |
|---|---:|---:|---:|
| 0 | 0.835 s | 0.670 s | 0.744 s |
| 1 | 0.966 s | 0.721 s | 0.840 s |

Compact batching helps; composite graphs have not yet improved this small
case beyond compact batching. They also incur capture costs. These timings
do not establish the saving on the production trace. A separate test uses
all 432 actual saved updates for one history from partition 95.

A live code-patch mechanism was investigated only on a disposable CPU test
process. This rental does not support the required debugger attachment, so
there is no validated way to change the running recovery in place. A restart
must be justified by enough measured speedup to offset replaying already
recovered partitions. The 432 committed updates remain recoverable either way.

### Test failures kept separate from production

- The first synthetic full-trainer setup failed before comparing the replay
  optimisation, in its baseline CUDA path. It was replaced with a targeted
  replay test.
- Composite graph capture required pinned topology metadata; fixed and
  rechecked.
- An actual-trace test initially tried to recapture after releasing a shared
  CUDA graph pool. Its setup now creates the intended engine once through the
  normal replay workspace.

Each failed test exited separately and the wrapper resumed production.

## Hardware audit

The previous second-5090 comparison was a matched test using the original
machine's tuned settings, **not a full per-machine optimisation sweep**.
It achieved 23.46 s/update and 24.57 s/update on the two benchmark topologies,
versus 26.39 and 34.65 on the original. Its higher rental price outweighed
these gains in cost per update. A restart for further tuning was unavailable;
the queued start was cancelled and the rental left stopped.

### PRO6000: concrete rental fault found

The earlier timeout was not an adequate hardware comparison. Additional
tests on 30 November found:

- Pinned host/GPU transfers around **29 GB/s**: PCIe transport itself was not
  catastrophically slow.
- Nine contraction tile choices across four batch sizes were measured. They
  did not explain or cure the whole-run slowdown.
- **During sustained 98–100% GPU activity, memory clock stayed at 405 MHz**,
  versus a reported maximum of **14,001 MHz**. Performance state was P5,
  memory utilisation about 85–94%, and power roughly 117–121 W.
- The ordinary `nvidia-smi -rmc` reset was denied by the host/container
  permissions. No attempt was made to bypass those permissions.

This low memory frequency makes the rental unsuitable for a meaningful
PRO6000 comparison. It plausibly explains the severe slowdown on large
working sets, but a normal-clock rerun is needed to quantify that explanation.
The bounded full-tree phase audit was stopped and its logs downloaded. Vast
confirmed the PRO6000, second 5090 and H100 all stopped at 00:16 UTC. Disks
were retained. The original research GPU remains running.

The larger-VRAM resident-state experiment has **not** been completed. No
claim that a healthy PRO6000 or H100 is poor value is supported. The user
subsequently explicitly approved the required solver/code/input uploads to
both rentals. The H100 received the audited bundle and saved trace probes;
the faulty PRO6000 remains stopped.

Receipts: `artifacts/pbs_uniform_six_20261129/hardware_results/63232169/`
(`frame_transport.json`, `game_matmul.json`, `pro6000_clock_audit.txt`,
`pro6000_phase_audit.log`).

## Recovery design requirement

A compact replay trace is useful as a last-resort recovery log. It should
not be our only restart mechanism for a long run at this tree size. A durable
regret-state checkpoint would need roughly the compressed RAM-state size,
not just the 285 MiB trace. Current free disk space is only about 8 GiB.
The sensible design is a bounded periodic full checkpoint plus the subsequent
trace, with checksums and atomic publication; intermediate recovery partitions
should also be restartable. Storage capacity and checkpoint I/O must be
budgeted explicitly before continuing to thousands of updates.

This section records the design conclusion, not a claim that such a checkpoint
already exists or has been saved.

## H100 recovery result and full-update comparison, 30 November

The full partition-17 replay used all 246 hands, both parent histories,
their 306 selected child groups, and all 432 saved updates. These are
**one partition's recovery replay timings, not full-tree training updates**.

| Mode | First 272 updates plus setup | Last 160 replay updates | Seconds per replay update, last 160 | Numerical result |
|---|---:|---:|---:|---|
| Existing replay |232.978 s|124.976 s|0.7811|Reference|
| Compact batching |95.923 s|67.705 s|0.4232|Parent/child regrets and early averages identical|

The compact path reduced the last-160 time by **45.8% (1.846x throughput)**.
Measured child work fell from109.917 to52.648 CUDA seconds; parent work was
unchanged at about12.48 seconds. The graph variant subsequently failed the
large-trace numerical comparison (maximum observed difference190.099), despite
passing earlier small tests. It is **not accepted or deployed**. The saved
result's overall `passed:false` refers to that unfinished/failed all-mode
comparison; the compact row itself recorded zero discrepancy against baseline.

Receipts copied to the laptop:
`artifacts/pbs_uniform_six_20261129/hardware_results/h100_recovery_p17.json`
and `h100_recovery_p17.log`.

After confirming the H100 was idle, launched the existing bounded hardware
coordinator on instance63234042. It runs the two same six-update topology
benchmarks used for the5090 comparison, followed by the opt-in48GiB resident
state test (with its small exact parity gate and return-to-host timing control).
The coordinator downloads/verifies results and requests rental stop even on
failure. These full-update and resident-state results are **pending**; no H100
training-speed or cost-efficiency conclusion is supported yet.

At current rental prices, H100 must achieve about9.7s/update on the grown
benchmark or12.8s/update on the full10M stress benchmark to match the original
5090's measured cost per update. The original5090 remains in its uninterrupted
production recovery while these tests run elsewhere.
