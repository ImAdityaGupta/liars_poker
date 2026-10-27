# Two optimized P2 decisions against fixed P1 policies

## Motivation

The R/rho diagnostic optimizes P1's first two decisions before handing off to
its own frozen D1 continuation. The M/mu diagnostic optimized only P2's first
decision. We want to measure how much additional weakness a second optimized
P2 decision exposes, and whether it leads to longer games.

Targets, in order: **M10+B**, **pure B**, and **complete hybrid S1 at 13,500**.
Each target gets its own full receding D1 responder. Compare three attackers:

1. Ordinary D1 throughout.
2. Optimized P2 first decision, then that same D1.
3. Optimized P2 first two decisions, then that same D1.

All main scores are **P1 win rates**. Lower means a stronger attacker. These are
restricted attacks, not exact exploitability, and sampling can make a nominally
larger attack class produce a weaker learned attacker.

## Fixed-target range sampling

At `(c,r,a)` with P2 hand `y`, form the unnormalized P1-hand weights

`w(x,y) = chance(x,y) * P1(c | x) * P1(a | x,c,r)`.

Their sum over `x` is the chance-and-P1 reach mass of this P2 information set.
Normalize only to sample possible P1 hands. P2's own previous action probability
is excluded: its first decision is being optimized too, and its remembered
action does not further distinguish P1 hands at a fixed public history.

For every legal second action, estimate the P1 payoff using **64 samples of P1
hands and continuation randomness**. P1 follows its fixed suffix (B or S1),
while P2 follows its own frozen full D1 at every subsequent turn. Sampled hands
and random numbers are shared across candidate actions within an information
set. A sample is not 64 repeats for every opposing hand: this averages over the
target's known posterior directly.

CALL and raising claim 68 are exact range-weighted expectations. The latter
forces P1 to CALL. Zero-reach hand rows need no rollouts; no positive-reach rows
are pruned merely for being rare. Choose the second action minimizing expected
P1 payoff. Store both this best value and the value of ordinary D1's chosen
second action. Those two values supply the two optimized-first diagnostics.

Then optimize P2's first decision by backward induction, integrating P1's fixed
opening/response probabilities and the **unnormalized** reach masses above.
No CFR, root gadget or neural value approximation is used. Decisions are keyed
only by public history and P2's own hand, never the actual hidden P1 hand.

## Cost and implementation

- 52,394 public three-claim histories; all legal P2 second actions are tested.
- Eight worker processes share a dynamic root queue.
- Four candidate raises per mixed-history GPU rollout batch; fixed suffix
  probability caching and native full D1 scoring are reused.
- Each completed root is atomically saved as a compressed NPZ containing action
  values, standard-error estimates, reach masses, selected actions and timing.
- Full hand-pair continuation tensors are not built. The packed action means
  would occupy about 0.43 GiB uncompressed; extra uncertainty arrays and per-root
  metadata increase this. The playable second-decision table is about 13 MB.
- Input hashes, sample budget and seed are pinned. Restart reuses completed roots.

The 16-root stratified M10 pilot took **11.32 s**, including startup, and
**19.89 summed worker-seconds**. Increasing the action batch from 4 to 16 gave
11.18 s / 19.12 worker-seconds, an insufficient difference to justify the larger
memory footprint. Retain four. The pilot suggests roughly **2–3 hours for M10**,
but it is small: the earliest production histories are much more expensive.
B and S full runtimes are unmeasured. This is an hours-scale diagnostic.

## Evaluation and interpretation

Replay **65,536 fresh paired deals** for each of the three attackers against
each target. Common evaluation randomness is separate from construction data.
Report P1 wins with 95% sampling CIs, plus paired changes for one-minus-D1,
two-minus-D1, and two-minus-one. Also report the probability of reaching P2's
second decision and P1's third decision, with CIs, and termination-depth mass.

Optimized in-table values are only construction predictions. Selecting among
noisy action estimates is optimistic, so they are not substituted for replay
scores. A weaker measured two-decision attacker would motivate more samples or
better allocation; the larger action class alone does not certify improvement.
The initial run uses a fixed 64-sample budget, not adaptive refinement.

## Validation

Passed on the trainer in 2.34 s:

- Posterior weights versus the established responder: maximum error **3.33e-16**.
- Mixed-history rollout versus the validated single-history P2-responder path:
  maximum error **0** on the check trajectories.
- Ordinary D1 whole-game replay versus the existing evaluator: maximum error **0**.
- Exact terminal-raise values and conserved terminal probability mass.

The first rollout reference check accidentally used the older rho-only code,
which hardcoded a P1 responder. That mismatch was resolved by using the already
validated two-seat implementation. The previous rho builder was backed up as
`rho_builder_before.py` in this experiment directory; its default P1-attacker
path is unchanged by the two-seat extension.

## Live run and artifacts

The user authorized pausing rho. Its B column was paused with **380,352 /
864,501 histories completed**, with compressed completed blocks preserved. The
VM remains rented and running. Mu continues on the separate 5090.

- Trainer: instance **55757575**, `175.155.64.241:19239`.
- Run: `/root/liars_poker/artifacts/cfr69_two_reply_attack_20261026`.
- Runner: `scripts/run_cfr69_two_reply_queue.py`, tmux `cfr69_two_reply`.
- Dashboard: **http://localhost:18803**, tmux `cfr69_two_reply_dashboard`.
- Local tunnel: `scripts/tunnel_cfr69_two_reply.ps1`.
- Construction: `TARGET/roots/`, `identity.json`, `progress.json`.
- Playable attacker: `TARGET/attacker.npz` after backward induction.
- Scores: `TARGET/evaluation/{metrics.json,paired.json,sampling.json}`.
- Per-game wins/reach samples: `TARGET/evaluation/*_samples.npz`.

Queue launched at **22:06 UTC** on the VM. Initial production checks showed
95% GPU utilization and eight active workers. The queue runs M10, B, S, then
restarts rho from its saved blocks. A caught queue failure also releases the
evaluation work and attempts to resume rho; the dashboard retains the failure.
The rho launcher return code is recorded in `rho_resume.json` and actual rho
progress must still be checked rather than inferred from that return code.

M10 results are recorded below. The user subsequently ended the remaining
B/S queue and returned the GPU to rho. Pilot artifacts remain separate from
production score claims, and no experiment artifacts were deleted.

### M10 completed results (reviewed 27 October)

65,536 fresh paired deals per attacker; all scores below are **M10+B P1 wins**,
so lower means stronger attack. B and S results were still pending at review.

| P2 attacker | P1 win rate, 95% CI | Reach P2 second decision | Reach P1 third decision |
| --- | --- | ---: | ---: |
| Full D1 | 48.6908% [48.3464, 49.0351] | 28.9201% | 8.8330% |
| Optimize first, then full D1 | 48.4980% [48.1562, 48.8398] | 32.4435% | 12.7956% |
| Optimize first two, then full D1 | 48.6706% [48.3350, 49.0062] | 35.9710% | 21.5184% |

Paired changes in P1 wins, in **percentage points**:

- One minus D1: **−0.1928**, 95% CI **[−0.4644, +0.0788]**.
- Two minus D1: **−0.0202**, 95% CI **[−0.3585, +0.3182]**.
- Two minus one: **+0.1726**, 95% CI **[−0.1026, +0.4479]**.

Thus the two-decision attacker has no demonstrated score advantage in this
evaluation. It materially changes play, however: P1's third decision is reached
about 2.44 times as often as against D1. Similar final scores do not mean it
selected the same actions or failed to reach its extra decision.

Construction predicted **48.3852%** P1 wins with one optimized decision and
**47.7508%** with two. Fresh replay instead measured 48.4980% and 48.6706%.
The larger attack therefore has a **0.9198-point optimistic prediction gap**,
versus **0.1128 points** for the smaller attack. This is consistent with selection
among noisy 64-sample action estimates; backward induction can then favor early
actions leading to overestimated later opportunities. It is not by itself proof
that sampling is the sole cause, or that a more accurately optimized second
decision has no value. Evaluation CIs condition on the constructed attacker and
do not measure variability from rebuilding it with different samples.

If pursuing M10 further, the useful next diagnostic is independent revaluation
of chosen second actions versus D1 and close alternatives at consequential
roots, with extra samples there. Simply playing more evaluation games would
tighten score CIs without repairing construction error. No new runs or settings
changes were made for this review.

### User-requested handoff back to rho (27 October)

After reviewing M10, the user chose to leave this diagnostic here and resume
rho. Confirmed instance **55757575** was rho's original GPU, with its saved
`attack_pause.json` and paused `column_b` state. Stopped only the fixed-target
queue PID 1136018 and its ten descendants, verified they had exited, then used
the existing `scripts/start_cfr69_rho.sh` launcher. M10's complete roots,
playable attacker, predicted scores, fresh scores and paired samples remain.
Partial B construction (**9,101 / 52,394 roots**) also remains; S was not run.

Rho resumed under PID **1140224**, reusing **380,352** saved B-column histories.
Verified it advanced to **382,240 / 864,501** after 47.3 seconds of resumed
construction. Dashboard **http://localhost:18801** reports `running / column_b`;
the original eight-worker, 16-replicate configuration is unchanged. The
fixed-target dashboard remains available at port 18803 with the queue marked
stopped. Handoff records: `user_finish_handoff.json` and `rho_resume.json`.
No VM was stopped, and mu/18e runs were not touched.

### Production speed check after 53 minutes

Read-only inspection found **11,102 / 52,394 roots completed** after
3,156 seconds. The eight workers accumulated 25,066 worker-seconds, close to
eight times elapsed time; there is no evidence of an idle-worker tail here.
GPU utilization was 93% at the preceding dashboard check.

Recent throughput was **5.44 roots/s over five minutes**, **4.52 over fifteen**,
and **4.19 over thirty**. Completed first-claim groups 0 through 4 averaged
2.58, 2.36, 2.15, 1.99 and 1.82 worker-seconds/root respectively. The median
completed root cost 0.334 seconds, but the 99th percentile cost 29.6 seconds
and the slowest cost 75 seconds. These are elapsed times under eight-worker
concurrency, not isolated GPU kernel timings.

The construction evaluates all legal second raises across all public roots,
not just roots encountered in the eventual evaluation games. There are
864,501 increasing four-claim histories. Excluding the 50,116 with final
claim 68 (handled exactly), up to 814,385 histories require sampled
continuations. At 126 active P2 hands and 64 samples this is about **6.57
billion initial trajectory slots** per target, before early termination and
zero-reach exclusions. Each surviving P2 turn uses the full frozen D1
responder, which itself evaluates candidate raises using opponent ranges.
The 64 samples therefore do not turn this into a cheap fixed-network rollout.

At the recent five/fifteen-minute rates, M10 has approximately **2–2.5 hours
remaining**, or **3–3.5 hours total**. This is a rate extrapolation, not a
guarantee: later histories tend to be cheaper, and each new first-claim group
starts with more expensive early raises. The original 16-root pilot was too
small to give a reliable 2–3 hour estimate. B and S remain unmeasured; this
estimate applies only to M10, not the complete three-target queue.

No run settings were changed during this inspection. Rho remains paused and
mu continues separately. `scripts/report_cfr69_two_reply_runtime.py` reads
saved root timings without using CUDA or modifying the run.

### Exact pruning optimization

The user requested efficiency improvements. A bounded profile suspended the
attacker process tree and resumed it automatically afterward; no rho or mu
training was launched on top of the profile. For the unusually expensive root
`(0,1,2)`, the baseline took 50.11 seconds in isolation, including 28.78 seconds
in neural probability queries (146.1 million network rows) and 17.00 seconds
in D1 action scoring. The full D1 continuation, including its repeated
lookahead queries, is the principal cost.

Implemented three exact shortcuts in `scripts/cfr69_two_reply_fast.py` and
the builder:

1. If a P2 hand can win with certainty by calling at the optimized second
   decision, skip its alternative-raise rollouts. Check positive probability
   support explicitly, without discarding small positive probabilities.
2. Apply the same test inside the frozen D1 continuation before requesting
   networks for candidate raises. CALL is first in the existing tie rule and
   no other action can exceed a certain win.
3. Return exact CALL probabilities at final-claim nodes instead of querying
   the neural network there.

The original random numbers are generated before filtering hands, preserving
the sampled streams for all retained rows. Unevaluated dominated action values
are stored as NaN with `q_evaluated=False`; the selected action, its value and
the D1 action's value remain finite. These omitted entries are not consumed by
backward induction. Exact final-claim raise values remain populated.

Matched single-worker timings (seconds, while production workers were suspended):

| M10 root | Before | After | Speedup |
|---|---:|---:|---:|
| `(0,1,2)` | 50.107 | 45.374 | 1.10x |
| `(0,2,36)` | 0.768 | 0.502 | 1.53x |
| `(7,15,43)` | 0.576 | 0.354 | 1.63x |
| `(8,49,66)` | 0.0093 | 0.0091 | negligible |

Selected best actions and D1 actions matched exactly on these roots; maximum
selected-value difference was 2.98e-8. An additional twelve comparisons across
M10, B and S, including the last public root, also had identical selected
actions and values (with all evaluated action values checked within 3e-6).
Evidence is saved in `profile/` and `shortcut_checks.json` on the VM.

The queue now enables `--exact-shortcuts` for all remaining targets, retaining
eight workers, 64 samples per hand/action, and full D1 continuation. Completed
roots are reused unchanged. The scoped restart records prior progress in
`shortcut_restart.json` and bypasses automatic rho resumption so that rho
remains paused during evaluation. These small matched tests establish a real
improvement but do not justify claiming a 1.5x whole-run speedup: expensive
early roots benefit less, and production workers share the GPU.

### Actual batch-size audit

In response to the user's batching question, instrumented neural forwards and
swept larger settings with production temporarily suspended and automatically
resumed. `scripts/audit_cfr69_two_reply_batches.py` records the full batch-size
histograms in `batch_audit.json`; the local copy is
`artifacts/cfr69_machine_bench_20261026/two_reply_batch_audit_early.json`.

Current batching has three separate levels: four candidate raises per rollout
(up to 32,256 sampled trajectories), 32 D1 public histories per query group,
and at most 512 candidate opponent histories times 126 hands per neural
forward (64,512 rows). Native grouping deduplicates repeated history/hand
requests. Eight independent workers share the GPU; there is no cross-worker
central inference batcher. Dynamic work assignment is by public root.

| Raises / D1 group / neural history cap | Early root `(7,8,20)` seconds | Middle root `(7,15,43)` seconds | Early / middle neural calls |
|---|---:|---:|---:|
| 4 / 32 / 512, baseline repeated at end | 4.770 | 0.365 | 267 / 22 |
| 4 / 128 / 512 | 4.749 | 0.347 | 191 / 16 |
| 4 / 512 / 2048 | 5.971 | 0.342 | 71 / 12 |
| 16 / 128 / 1024 | 6.064 | 0.378 | 103 / 8 |
| 32 / 128 / 1024 | 5.805 | 0.362 | 102 / 7 |

The first baseline early-root pass took 5.665 seconds; repeating it at the end
gave 4.770 seconds. Consequently the apparent initial benefit from group 128
is not established after accounting for warmup/order effects. The current
early-root forward batches averaged about 33,448 rows (8,930,502 rows across
267 calls). The middle-root average was 17,697 rows. Small tail batches exist,
but the work is substantially batched already. The sweep included forwards
up to 258,048 rows, without establishing a speed improvement.

All tested configurations selected identical best and D1 root actions.
Larger action batches slightly changed intermediate floating-point results
and the number of subsequent queried histories, reinforcing the need to check
outputs when tuning them. These are small single-worker tests, not a proof of
optimal eight-worker scheduling. Production settings were retained; production
was verified resumed at 18,184 completed roots. No worker-count change was made.

### Dashboard timing correction

The previous `items/s` and decimal-hour display used only the latest build
session, although the root count included saved work from before the restart.
The throughput calculation subtracted reused roots correctly, but its scope
was not labelled and the elapsed-time display misleadingly reset.

The dashboard now shows total target build elapsed time in **minutes**, taken
from the first recorded build start (including pauses and restarts), plus
**roots/min averaged since restart**, current-session minutes, new roots and
reused roots. Completed build timers stop at the recorded completion event.
The stale pilot runtime estimate was removed. Timing and browser-render checks
passed; only the dashboard service was restarted, leaving the active queue
and workers running.
