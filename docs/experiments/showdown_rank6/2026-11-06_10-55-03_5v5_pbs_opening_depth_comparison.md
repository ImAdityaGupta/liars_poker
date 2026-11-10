# 5v5 PBS: a deeper opening with the same frozen network

## Question

Does searching four public actions at the opening improve play over two-action
blocks, with no additional value-network training? This tests search depth and
block length together. It does not isolate either from the other.

## Frozen inputs and protocol

Training paused cleanly after **round 29**, at 10:43:46 UTC on 6 November.
That network has 9.389 measured training hours and 28,248 collected PBS targets.
Checkpoint: `artifacts/pbs55_20261105/main/round0029.pt` on research VM 58333403.
The runner records its SHA-256 in the comparison's `config.json`.

| Setting | Normal evaluation | Deeper opening |
|---|---|---|
| Opening search | 2 public actions | 4 public actions |
| Later search | 2 public actions per block | 2 public actions per block |
| CFR+ | 512 alternating updates | 512 alternating updates |
| Legal raises | All | All |
| Leaf values | Frozen round-29 network; exact terminal CALLs | Same |
| Opponent | Frozen showdown 5v5 74k hybrid | Same |
| Evaluation | 512 trajectories per seat | 512 trajectories per seat |

The defender plays its selected strategy within the whole block, and resolves
at the next block boundary. There is no new root safety gadget in this test.
The actual fixed opponent plays its own policy throughout.

Within each trajectory and each block, the defender independently samples a
private iterate with probability **P(t) = t / sum(1,...,512)**. It then samples
actions from that iterate's policy. In the four-action opening, the same sampled
iterate governs both of the defender's early decisions. Later blocks use fresh
draws. Model belief factors are updated with the selected local strategy;
the scoring joint posterior is updated with the actual policies' action
likelihoods, including the frozen opponent's.

Both variants use the same random uniforms indexed by seat, trajectory, public
ply and draw channel. Scores integrate over all private-hand pairs, including
deal probabilities and blockers. Control-variate coefficients are frozen from
the independent round-8 pilot, never fitted to the reported trajectories.

The trajectory count is fixed in advance. Plots update after each **complete,
preassigned 128-trajectory cohort per seat**. We do not report the subset of games
that happened to finish quickly. Nominal 95% intervals describe sampling noise
at each checkpoint; repeated looks are not a sequential significance test.
The runner also reports paired differences when both variants have completed
the same cohort. These are fixed-opponent win rates, **not exploitability**.

## Memory and speed

The full four-action opening contains 919,311 public nodes, 1,024,235 edges,
and 814,385 nonterminal neural leaves (forced final-claim CALLs are exact).

Two representation changes make this fit:

1. Share exact CALL payoff matrices by latest claim, instead of repeating a
   246-by-246 matrix for every public CALL node.
2. Stream the opening iterates. Preassign each trajectory its linearly sampled
   iteration; when that iteration is produced, play its opening block and retain
   only the resulting trajectory state. Discard the large iterate afterwards.

The second change preserves the same distribution as storing all 512 iterates
and selecting afterwards. No policy averaging, iterate truncation, hand pruning,
or action restriction is substituted.

Real 5090 timing using the saved round-29 network:

| Measurement | Result |
|---|---:|
| First depth-four update | 2.408 s |
| Subsequent updates | 1.970 / 1.972 s |
| Peak allocated GPU memory, timing test | 18.912 GiB |
| Projected 512-update opening | 16.83 min |

That opening solve is shared across all trajectories. The normal evaluation is
expected to take roughly 30 minutes; the deeper variant adds the approximately
17-minute opening, but needs fewer subsequent local solves because its first
block covers four actions. End-to-end timings remain to be measured.

Six checks passed: shared-payoff backup and CFR policy equivalence on small
trees, streamed-versus-stored two-action evaluation, and a complete four-action
streamed evaluation. Mathematical equality is checked at tight double-precision
tolerance; evaluation checks use float32 tolerance. The deeper implementation
changes floating-point operation grouping, so it does not claim bitwise equality.

## Live run and artifacts

Started **10:55:09 UTC**, normal evaluation first, deeper opening automatically
afterwards. Training remains paused when both finish.

- [Dashboard 18810](http://localhost:18810): opening-depth comparison panel,
  P1/P2 and balanced win curves, numeric CIs, paired differences and live stage.
- Run directory: `artifacts/pbs55_depth_comparison_20261106`.
- `config.json`: exact checkpoint identity and fixed evaluation settings.
- `depth2_final.json`, `depth4_final.json`: final scores and raw trajectory data.
- `depth{2,4}_nNNNN.json`: complete cohort results for reproducible intermediate plots.
- `summary.json`, `events.jsonl`, `run.log`: live evidence.
- `check.log`: correctness checks and the measured GPU timings above.

Implementation: `scripts/pbs_deep_opening.py`,
`scripts/run_pbs55_depth_comparison.py`, and the optional streaming/cohort path in
`scripts/pbs69_claim_order_eval.py`. Existing training settings are unchanged.

## Completed results

Each row uses512 complete trajectories per seat against the frozen74k opponent.
Brackets are95% sampling intervals. Both use the identical round29 network.

| Deployment | P1 win | P2 win | Equal-weight seat average | Total evaluation time |
|---|---:|---:|---:|---:|
| Depth2 throughout |50.344% [49.417,51.271]|45.350% [44.460,46.240]|47.847% [47.204,48.490]|43.61 min|
| Depth4 opening, then2 |50.159% [49.194,51.125]|46.494% [45.526,47.462]|48.327% [47.643,49.010]|35.35 min|

The final paired depth4-minus-depth2 differences are:

- **P1:** -0.185pp [-1.466,+1.096]: no clear change.
- **P2:** +1.144pp [+0.114,+2.174]: evidence of improvement in this comparison.
- **Seat average:** +0.480pp, approximately[-0.342,+1.301]: an overall gain is
  not yet established. This combines independent seat-specific paired errors.

The deeper opening itself took17.20minutes; all subsequent play took18.15minutes.
The depth2 opening took4.59seconds, but subsequent play took43.53minutes.
Thus the more expensive shared opening reduced total measured evaluation time
by about19%. This is an amortized result for512 trajectories/seat, not the latency
of solving a single new game. It includes changes in the reached histories and
in how frequently the agent resolves; it does not isolate depth alone.

Interpretation: this supports further investigation of deeper opening blocks,
especially for P2. It does not establish lower exploitability or a clear overall
advantage. No training settings were changed based on this small comparison.

Evidence: [saved dashboard results and training review](../../data/pbs55_progress_20261106.json).
The live comparison panel retains all four complete-cohort points and paired CIs.

### Training resumed

Both evaluations completed at12:14:07 UTC on6November (79.02 minutes total).
The user then authorized resuming training. At12:40:57 UTC the existing trainer
started round30 from the saved round29 checkpoint, preserving its depth-two
recipe, optimizer, replay and evaluation schedule. GPU100% and99GiB free were
verified. The comparison results remain separate and visible on dashboard18810.
