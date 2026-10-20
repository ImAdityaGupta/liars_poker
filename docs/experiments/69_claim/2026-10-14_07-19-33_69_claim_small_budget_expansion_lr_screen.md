# Small-budget expansion allocation and regret LR

## Question

At approximately equal own-claim edges per update, is it better to use many
shallow roots or fewer roots with broader expansion? Does the answer change
between regret LR 1e-4 and 3e-4? Earlier L/E runs changed both update size and
fitting exposure, so they did not isolate this allocation question.

## Arms and recipe

Nine expansion schedules, each with L1 = 1e-4 and L3 = 3e-4: 18 arms.

| Schedule | Own-claim caps by own decision |
|---|---|
| A2 | full / 2 / 2 / … |
| A4 | full / 4 / 2 / 2 / … |
| A8 | full / 8 / 2 / 2 / … |
| B4 | full / 4 / 4 / … |
| B84 | full / 8 / 4 / 4 / … |
| B8 | full / 8 / 8 / … |
| C12 | full / 12 / 6 / 2 / 2 / … |
| C20 | full / 20 / 10 / 2 / 2 / … |
| C30 | full / 30 / 15 / 2 / 2 / … |

Every arm starts from scratch with seed 17, identical initial network weights,
empty replay and fresh optimizers. CALL is evaluated separately; it does not
consume the claim cap. The highest-regret claim is guaranteed, with remaining
claims sampled uniformly without replacement. Opponent actions are sampled
once. The recursive Q256 baseline uses the existing training recipe: up to
128 training edges per traversal layer per original 128-root group, 200 fitting steps every five measured
training minutes, with the first fitting opportunity after 30 seconds. Q is
not used until its fitter reports readiness.

The operational edge target is **200,000 sampled own-claim edges per iteration**.
Initial roots use the tiny frozen calibration, then a controller adjusts every
five iterations, by at most a factor 1.5, using observed edges/update. Actual
root counts retain a 1:4 player split, with a minimum of one/four roots and
five-root total increments. This is a target, not an exact per-iteration
budget: policy/tree changes and random traversal outcomes cause deviations.
Record counts constrain roots before the regret buffers can overflow.

Regret MLPs are 2048×2048, cumulative conditional aggregate-then-clip,
plain MSE, no reach multiplier or division by iteration. Each player has 24
regret fitting steps, batch 4096. Strategy MLPs are 1024×1024 with six online
fitting steps, batch 1024, linear averaging. Replay capacities remain 8M
rows/player. Traversal microbatches initially were 128; the validated per-schedule
overrides below apply going forward. Call averaging is
off. Fixed LRs intentionally isolate the LR/allocation interaction.

## Running and evaluation

One 5090 rotates through all 18 arms in **500-iteration blocks**, indefinitely
until a PAUSE request. These are separate trajectories, not 18 simultaneous
GPU workers. Each block produces an O4 policy, using the established warm
Adam/cosine 1e-3→1e-5 weighted-CE recipe: 5,000 steps/player, batch 16,384,
fit on a frozen reservoir on the trainer GPU. O4 does not replace or modify
the six-step online strategy network. O4 and checkpoint time are excluded
from measured training minutes but are real experiment costs.

Only completed O4 policies and metadata are sent to the A4000 evaluator.
Depth-1 CALL-leaf evaluation never runs on the trainer. Each snapshot first
gets 2,000 random-hand games/seat, then 10,000. New iteration-labelled
snapshots have priority within each stage; after all have reached the stages,
the queue continues extending the least-evaluated policies, without a hard
sampling cap. It checks for new arrivals between short batches. Existing
historical policies remain available as fallback work.

Confidence intervals measure Monte Carlo uncertainty of this fixed responder,
not the gap to exact best response. Depth-1 scores are screening evidence;
close candidates may require more evaluation or a stronger responder.

## Storage and monitoring

Each arm retains one rolling resumable checkpoint, losslessly gzip-compressed;
there is no sequence of large replay/checkpoint archives. O4 frozen fitting
inputs are deleted after publication. Policies and small logs accumulate.
Checkpoint writes/restores reserve disk headroom; insufficient space stops
the scheduler rather than deleting existing work or overflowing the disk.
Compression does not change tensor values, replay capacity or optimizer state.
All rolling checkpoints stay on the trainer. Checkpoint offloading is disabled:
only completed O4 policies and their metadata are transferred to the evaluator.
The eight old L/prefix/E rolling checkpoints and smoke checkpoint files were
approved for deletion on 14 October, freeing space without removing historical
policy snapshots, logs or measured results. Those old runs are no longer
resumable, but the new 18-arm trajectories retain their local rolling states.

Dashboard: **http://127.0.0.1:18783/**. It shows the six per-iteration work-unit
graphs, arm statuses, rolling checkpoint sizes and depth-1 O4 scores with
95% intervals. The older results dashboard remains on 18782.

Trainer root: `artifacts/cfr69_allocation_screen_20261014`.
Graceful pause: create `PAUSE` in that root. Resuming the same launcher skips
finished blocks and restores each arm's rolling state. Remove PAUSE only
when resuming is intended. There is no 1,000-iteration cap.

## Results (scores as of 14 October, 23:28 UTC)

**Sustained expansion wins, and LR 3e-4 beats 1e-4 for every schedule.**
full/8/8 at LR 3e-4 has led at every snapshot. At 2,500 iterations, about 498M
sampled own-claim edges, it scores **0.252** (95% interval 0.247–0.257).
full/2/2 at the same LR scores 0.391.

These are one-seed results scored by the fixed depth-one CALL responder. They
are lower bounds that show which recipes are ahead, not exact exploitability
or a floor. The [work-unit explainer, section 8](../../explainers/training_work_units_roots_edges_updates_and_fitting.md)
has the full set of figures for both screens, including per-iteration roots,
achieved edges per update and realised tree size.

### Every policy over training

![Depth-one CALL score against cumulative edges for every scored snapshot, three panels, log-log](../../figures/natural_units_69_screens_trajectories.png)

Each line joins one arm's O4 snapshots, which arrive every 500 iterations, or
about 100M edges. The left and middle panels are this screen. The right panel
is the [follow-up screen](2026-10-14_16-18-15_69_claim_expansion_fitting_and_lr_screen.md),
shown for comparison.

| Schedule | 1e-4, 2,000 | 3e-4, 2,000 | 1e-4, 2,500 | 3e-4, 2,500 | Edges per root, 3e-4 latest |
| --- | ---: | ---: | ---: | ---: | ---: |
| full/2/2 | 0.493 | 0.413 | 0.461 | 0.391 | 89 |
| full/4/2 | 0.430 | 0.371 | 0.389 | 0.351 | 114 |
| full/8/2 | 0.425 | 0.365 | 0.396 | 0.344 | 160 |
| full/4/4 | 0.375 | 0.327 | 0.343 | 0.309 | 134 |
| full/8/4 | 0.349 | 0.325 | 0.327 | 0.309 | 183 |
| full/12/6/2 | 0.386 | 0.347 | 0.352 | 0.332 | 234 |
| full/20/10/2 | 0.369 | 0.328 | 0.349 | 0.304 | 428 |
| full/30/15/2 | 0.355 | 0.311 | — | — | 607 |
| **full/8/8** | 0.320 | **0.263** | 0.305 | **0.252** | 233 |

Lower is better. 95% scoring intervals are about ±0.003–0.005. full/30/15/2
had not finished its 2,500-iteration block or scoring at this time.

### What the results say

1. **Where the breadth goes matters more than how much.** full/8/8 and
   full/12/6/2 use the same breadth per deal (about 233 edges per root, about
   860 roots per iteration), yet score 0.263 against 0.347 at 2,000 iterations.
   full/30/15/2 explores 2.6× more per deal than full/8/8 and is worse.
   Schedules that keep several claims open at every later own decision beat
   those that open wide and then collapse to 2.
2. **The ends of the ranking are stable; the middle is not.** full/8/8 at 3e-4
   led and full/2/2 trailed at every snapshot. Mid-ranked arms swap; for
   example, full/4/4 overtook full/20/10/2 at 3e-4.
3. **LR 3e-4 beat 1e-4 for all nine schedules,** by 0.016–0.080 at 2,000 and
   2,500 iterations. The regret-fit diagnostics agree. At 1e-4, each fit moves
   the network about 0.3–0.4 of the gap to its targets; at 3e-4, about
   0.42–0.53. Medians over iterations 1,950–2,000, player 1 / player 2:

   | Schedule | Movement ratio r, 1e-4 | Movement ratio r, 3e-4 |
   | --- | --- | --- |
   | full/2/2 | 0.37 / 0.40 | 0.47 / 0.50 |
   | full/8/8 | 0.38 / 0.34 | 0.48 / 0.45 |
   | full/20/10/2 | 0.34 / 0.36 | 0.43 / 0.43 |
   | full/30/15/2 | 0.39 / 0.41 | 0.50 / 0.53 |

   After each fit the error on the visited information sets barely falls,
   because each set is visited about once and its target is a single noisy
   sample. The 18-claim LR-controller band (0.7–0.95) therefore does not carry
   over to 69 claims.
4. **Better-trained policies make broader trees.** At equal schedule, the 3e-4
   arms end with more edges per root than the 1e-4 arms: for example 233
   against 175 for full/8/8. At a fixed edge budget that costs roots, yet
   those arms still score better.

### Breadth and quality together

![Depth-one CALL score against window edges per root, every arm joined over training](../../figures/natural_units_69_screens_breadth_trajectories.png)

Each arm keeps to a breadth band set by its schedule and improves mostly
vertically. Most arms trace a hook: trees narrow sharply after the first 500
iterations, as the policies learn to call, and then slowly broaden.

### Cost per iteration

![Median time per iteration split into traversal, regret fit and online strategy fit, for every arm](../../figures/natural_units_69_screens_iteration_time.png)

On this trainer every schedule costs 257–361 ms per iteration. Q refits, O4
and checkpoints are excluded. Traversal is 43–54% of that time; the fixed
24-step regret fit, about 115 ms, is most of the rest. At 200k edges per
update, iterations cost about the same whatever the schedule. Comparing arms
by iteration is therefore close to comparing them by time on this host.

The hatched segments add the costs paid once per 500-iteration block, divided
by 500. Per block that is about 133 s of O4 refitting, 89 s of checkpoint
writing and 55 s of switching to the next arm, against about 160 s of
training. Block boundaries are therefore 60–68% of this screen's wall time.
That is an artefact of rotating 18 arms in 500-iteration blocks, and it is
the main lever for running the next screen faster.

## Launch, validation and status

Expect edges/root to fall during early learning, allowing the controller to
increase roots/update. This is not evidence of convergence by itself.
Compare policy quality versus iterations, cumulative edges and time, together
with actual allocation and traversal/fitting costs. Better early quality need
not imply a lower asymptotic floor. Differences between L1/L3 also change the
tree distribution and must be interpreted as recipe interactions.

Launched 14 October 2026. All 18 arms are registered in the rotation, with
A2_L1 first; production logs, finite losses and GPU activity were checked.
The evaluator was actively extending historical depth-1 scores while waiting
for the first new 500-iteration policy. The dashboard, publisher and both VM
connections were checked after launch. The older E runs remain paused.

Validation: 28 local tests passed. All 18 configurations passed two-iteration
GPU smoke checks with shortened fitting; A2_L1 and C30_L3 also passed checks
with the real replay capacities and 24/6 online fitting steps. Compressed
checkpoints resumed successfully. Short O4 refits published policies without
changing the online strategy weights. A completed smoke policy transferred
to an isolated evaluator root and received finite depth-1 scores. These
two-game smoke scores are not experiment results. Full 5,000-step O4 fitting
is enabled for production snapshots.

As of 14 October around 23:05 UTC, 14 arms have completed the 2,500-iteration
O4 snapshot; C20_L1 is finishing its block and C20_L3/C30_L1/C30_L3 remain
at 2,000. A sensible stopping point is after all 18 reach 2,500 and their
snapshots publish, rather than continuing this broad screen indefinitely.
Pausing training need not stop the evaluator or dashboard. The chosen 200k
budget can be changed through the root's `edge_target.json`, but any such
change must be recorded when interpreting comparisons.

The rotation was paused after all 18 arms produced `00002500i/READY.json`.
The scheduler reports `paused`, no training child remains, and the policy
publisher remains active for evaluator transfer. The `PAUSE` marker stays in
the run root until a deliberate resume; the VM itself was not stopped.

### Storage interruption on 14 October

The first seven arms completed iteration 500 and published O4 policies. The
scheduler then exited during checkpoint offload: SCP transferred only about
340 MiB of A2_L1's 2.1 GiB archive before its fixed 900-second timeout. This
was not a training-loss failure, GPU failure, restart or full disk; the
trainer had about 23 GiB free. Complete local rolling checkpoints and O4
policies remained intact, and the evaluator continued running.

Checkpoint transfers now use rsync with partial-file resume and full append
verification. A 120-second **inactivity** timeout replaces the absolute
15-minute transfer limit. Recoverable transfer errors put the scheduler in
a visible storage-wait/retry state rather than terminating all arms. The
scheduler was restarted to resume the existing upload, then proceed with
B4_L3; it does not retrain the seven completed blocks. SHA-256 verification
still precedes removing a redundant local checkpoint. Slow archival can
still delay GPU training when disk headroom requires an offload.

The user subsequently approved removing the eight old rolling checkpoints and
smoke checkpoint files instead. The upload was cancelled and checkpoint
offloading removed from this scheduler and launcher. Training resumes from
the completed seven blocks with local-only checkpoint storage; evaluator
policy publication and continuous scoring are unchanged.

Cleanup removed the eight explicitly named historical rolling checkpoints
and 25 smoke checkpoint files: **88,114,526,025 bytes (82.06 GiB)** in total.
Trainer free space increased to about **105 GB**. The deletion ledger is
`approved_checkpoint_cleanup.json` in the current run root. All seven
completed current-arm checkpoints, historical policies, logs and results were
preserved. Only O4 policies and metadata continue to cross between the VMs.

### Implementation improvements: checkpoint commits and microbatches

The 500-iteration boundary previously serialized the full training state both
before O4 and again after it. O4 does not modify the training networks or
replay. The runner now retains the pre-O4 heavy checkpoint and commits only
updated progress metadata afterward. A unique checkpoint-generation ID and
matching iteration bind that metadata to its checkpoint; stale or mismatched
sidecars are ignored on resume. Training beyond the saved iteration still
requires a new full checkpoint. A GPU smoke test checked publication, resume
and the absence of a duplicated O4 snapshot.

A bounded, read-only traversal pilot tests microbatches 128, 256, 512, 1024 and
2048. Cold stress cases use 256/1024 roots with fresh regret networks and no
Q. Late cases use frozen A2_L1 regret/Q weights with each expansion schedule;
these are proxy workloads, not each arm's actual late policy. Cases have a
15-second timeout, and candidates above 26 GiB peak allocation are excluded.
The pilot selects the smallest batch within 5% of the fastest eligible time
across both workloads. This short pilot is not a long-run memory guarantee.

Chosen microbatches are operational overrides, leaving the original recipe
manifest intact. Changes are logged with their iteration, and actual sizes
are recorded in iteration logs. Expansion rules, fitting batches and fitting
steps do not change. Batch reshaping can change seeded Monte Carlo paths;
it does not promise bitwise-identical trajectories.

Q training records are capped per traversal layer/microbatch. Larger root
batches would otherwise reduce the number of collected Q rows. The cap now
scales by the number of original 128-root groups represented by a microbatch
(rounding partial groups up), preserving approximately the original sampling
budget per root. This does not affect which claims are expanded. Blocks that
started before the scaled-cap patch use the legacy fixed cap; activation of
the scaled budget is recorded in each arm's event log. Q fitting still follows
measured training time, so faster traversal also changes which iteration
first reaches a fitting-time milestone.

The corrected pilot explicitly splits each player's roots exactly where the
production trainer does; changing a setting on the low-level traverser alone
does not exercise microbatching. An initial direct-traverser timing pass was
discarded for that reason. The corrected pass completed 87 cases in 101 seconds
of case time, excluding checkpoint loading and warm-up.

| Schedule | Selected microbatch | Speedup across paired cold/late traversal cases | Maximum selected-case allocation |
|---|---:|---:|---:|
| A2 | 512 | 2.25× | 10.5 GiB |
| A4 | 1024 | 1.67× | 11.5 GiB |
| A8 | 512 | 1.34× | 11.9 GiB |
| B4 | 512 | 1.29× | 12.1 GiB |
| B84 | 512 | 1.26× | 13.7 GiB |
| B8 | 512 | 1.30× | 19.0 GiB |
| C12 | 256 | 1.15× | 16.1 GiB |
| C20 | 512 | 1.12× | 22.2 GiB |
| C30 | 128 | unchanged | 19.5 GiB |

C30's cold stress case failed at batch 256 with CUDA out-of-memory; it remains
at 128 rather than extrapolating from its much cheaper late-policy proxy.
These are short traversal-only timing comparisons, not measured whole-run
speedups or learning improvements. Existing O4, fitting steps and evaluation
cadence remain unchanged. Future blocks apply the overrides to both LR arms.
The timing table used the legacy fixed Q-row cap; production's scaled cap
can add some collection cost, so these factors are not promised end-to-end
speedups. C30's failure was observed in the pilot allocator configuration;
the retained 128 setting is conservative, not a claim that 256 can never fit.

The first completed optimized B8_L3 block confirmed the checkpoint saving:
the interval from the O4 snapshot journal entry to the final block summary
fell to **0.001 seconds**, instead of the previous 80–100-second full save.
All 29 local checks passed, including sidecar generation/iteration guards,
the real microbatch split loop and Q-record budget scaling. The GPU checkpoint
smoke test successfully resumed the single pre-O4 checkpoint using completed
sidecar metadata without repeating O4. Production training resumed and showed
finite losses with the larger microbatches.

[Corrected pilot data](../../data/cfr69_microbatch_actual_20261014.json).
