# 69 claims: depth-one CALL evaluation of saved snapshots

## Question

Does improving win rate against June 240m (J) and sparse 420m (S) also reduce
vulnerabilities found by a policy-specific responder? Panel strength is not
exploitability. Evaluate the saved O4 averages directly rather than training
another policy or changing the expansion experiment.

## Method

Reuse the batched depth-one CALL-leaf solver validated in the
[continuation pilot](2026-10-13_22-25-18_69_claim_depth1_frozen_continuation.md).
At each responder decision it considers own actions, opponent replies, and
CALL at the next own decision; it replans throughout the actual game. The
opponent policy is each snapshot being evaluated, not the June policy reused
as an opponent for all search calculations.

Sample the responder's hand from its exact deal distribution. Integrate
opponent hands using the exact posterior and sample opponent actions from
that belief. At terminal calls, score the posterior expected outcome.
Run independent seat streams and estimate discovered exploitability as
`p_first + p_second - 1`. Student-t intervals use empirical terminal-score
variance, not a Bernoulli approximation. They measure Monte Carlo uncertainty,
not the error from using a limited responder.

Evaluate all ready LR-screen O4 snapshots, the shared prefix, and J/S as
reference targets. First collect 2,000 games per seat per policy, then refine
to 10,000. Prioritize newest unfinished LR snapshots; finish a small block
before checking priorities again. A block contains at most 200 paired-seat
games and checks a 30-second limit between games. New snapshots are detected
automatically. Once the targets are met, wait for incoming policies without
repeating finished games.

June's existing 2,000-game CALL-leaf result is imported from the pilot's raw
scores after verifying identical policy-file hashes. It is not recalculated.
That pilot used a different random-input layout, so do not claim paired
comparisons between June's imported rows and the new snapshot rows. New rows
use a random stream keyed by seed and game index, independent of batch size
and restart timing. Save every first/second score and resume missing game IDs.
New policies share those input streams; actual action paths can still differ.

## Operations

Runner: `scripts/evaluate_cfr_plus_69_depth1_call_queue.py`.
Launcher: `scripts/start_cfr_plus_69_depth1_call_queue.sh EVAL_ROOT`.
Output: evaluator `artifacts/cfr69_lr_screen_eval/depth1_call/ARM/SNAPSHOT/`.
Each policy retains `games.jsonl`, a policy fingerprint, count, scoring time,
seat means and full confidence interval in `summary.json`.

The A4000 handles network inference; the solver uses two Torch CPU threads.
Existing CPU panel matches continue in their own tmux session. No training,
Q refit, O4 replay transfer or new rental is involved. Raw scores are small:
roughly tens of MB for the currently saved policies at 10,000 games per seat.
The 5090 is left untouched.

The existing port **18782** dashboard adds:
- depth-one discovered exploitability versus training minutes, with log y-axis;
- the same estimates versus iteration number, with logarithmic x and y axes;
- discovered exploitability versus J/S panel win rate;
- full intervals and game counts beside each existing match result;
- J/S reference levels, queue status and errors.

Lower discovered exploitability and higher panel win rate are desirable.
Nonpositive estimates cannot appear on a logarithmic graph; retain them and
all interval endpoints in the table. Intervals crossing zero are explicitly
identified as visually clipped. The comparison graph is descriptive, not a
claim that panel wins imply low exploitability.

Pause only this queue with `touch EVAL_ROOT/PAUSE_CALL_EVALUATOR`; remove that
file and rerun the launcher to resume. SSH disconnection does not stop tmux.
The separate panel evaluator is unaffected.

## Validation and status

Local tests cover deterministic resume inputs, newest-snapshot priority,
idempotent import of only the CALL pilot rows, dashboard data and JavaScript
syntax when Node is installed. Existing continuation/69-bit-history tests also
pass. A real CUDA smoke scored L1's 120-minute O4 policy in both seats with
finite outcomes; its two games are preserved for the full run, not repeated.

The queue is launched on evaluator instance 55757521. June's saved result is
0.26349 [0.24210, 0.28488] from 2,000 games per seat; new snapshot results
are preliminary until their counts reach the planned first-pass target.
Interpretation will follow once the snapshot curves have adequate coverage.
