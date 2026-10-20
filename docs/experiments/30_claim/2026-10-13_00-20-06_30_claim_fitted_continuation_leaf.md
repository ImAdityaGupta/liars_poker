# 30 claims: fitted continuation values for a stronger responder

## Question

Can a complete-return value model improve the existing depth-two responder by replacing its call-at-the-leaf assumption with a learned continuation value?

## Fixed target policy and reference

Use the saved O4 average from the 1,110-minute 5090 run:

`artifacts/cfr_plus_30_5090_archive/extracted_policies/cfr30_5090_export_20261007/cfr30_5090_lr1e4_fork_0210_20261006/snapshots/1110m/average_policy`

Its exact exploitability is **0.017200**. The existing depth-two estimate is **0.012447 ± 0.002847** (95% Monte Carlo half-width). The exact result measures the best possible response; the depth-two result is a lower bound and a useful control.

## Method

1. Train the existing action-conditioned fitted-return responder against the fixed O4 policy for 15 measured minutes on one RTX 5090. It learns action values from complete game returns while seeing only the responder's hand and public claim history. Save the value policy and training losses.
2. Compare two responders: ordinary batched depth-two search with its existing call-at-the-leaf rule, and the same search using the fitted responder's best legal action value at the leaf. Convert signed return predictions to win probabilities; at a leaf, use the larger of that prediction and the exact value of calling immediately.
3. Evaluate both responders on the same stratified weighted-hand sweeps. Use 30 shards × 58 sweeps per seat (60,900 hand cases per seat), identical seeded deals and opponent action uniforms for both arms. Average terminal outcomes over the opponent's posterior hand. Retain every shard so paired differences and intervals can be recomputed.

The continuation model never receives the actual opponent hand. Its value is an estimate used to select search actions; report only the responder's full-game scored result as a discovered-exploitability lower bound. The exact 0.017200 value remains the calibration target. This test measures whether the fitted leaf helps; it does not establish that the fitted value itself is calibrated or that the combined responder is near optimal.

## Interpretation

- A paired improvement over the call-leaf control, with an interval excluding zero, supports continuation values as a useful search leaf on this policy.
- No clear gain means either this short fit is weak or the leaf value does not help depth-two action selection; it does not rule out expert iteration.
- A score closer to 0.017200 means the responder recovered more of the known exact value. The gap to exact is responder approximation error, not Monte Carlo error.

## Run details

- Trainer: `scripts/run_cfr_plus_30_br_continuation_experiment.py train`.
- Paired scoring: `scripts/run_cfr_plus_30_br_continuation_experiment.py evaluate`.
- Output: `artifacts/br_continuation_30_1110m/`.
- Status: implementation and local smoke checks complete; 5090 run pending.
