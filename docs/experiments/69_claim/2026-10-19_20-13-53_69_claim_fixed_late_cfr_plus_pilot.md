# Fixed full-suffix CFR+ at late 69-claim histories

**Run date:** 19 October 2026  
**Question:** If we replace the snapshot's continuation at a reached late public history with a locally solved, fixed CFR+ policy, does its own depth-one CALL responder do worse?

## Setup

The blueprint is the pinned D8M 42,752-iteration average policy at `artifacts/cfr69_plateau_D8M_42752i/average_policy` (metadata and blobs SHA256 `7e1968341c374dc028e47a78058b940b8b2c005a07fa523d6c5d1b8565de604e`). We sampled 10,000 blueprint self-play deals and actions, seed 604069. The first public history reaching claim ID 60 or above occurred 405 times, across 297 distinct histories. Four histories were sampled with probability proportional to their observed frequency. Their counts sum to **9 of 10,000 games**, or 9 of the 405 observed late triggers. These are *exact public histories*, not all histories with the same last claim.

For each root, we computed the joint private-hand distribution conditional on that public history under blueprint play. CFR+ then solved the **entire remaining suffix through terminal CALLs**, with 100, 500, or 2,000 iterations and own-reach-weighted linear averaging. The resulting average policy was frozen as a sparse overlay at that root and its descendants. The snapshot supplies the policy elsewhere. No learned leaf values or depth cutoff were used in this pilot. This is local solving under blueprint ranges; it has **no safe-resolving gadget or whole-game safety guarantee**.

We evaluated each frozen policy and the snapshot against the repository's receding-horizon `LimitedBestResponse(depth=1)`, separately with the responder in each seat. For each root, 8,192 hidden-hand deals were sampled from the conditional blueprint posterior; the same deals and opponent-action uniforms were used for all iteration budgets and the snapshot. The depth-one responder recalculates its actions for each policy. Scores below are changes in the **responder's conditional win probability**, in percentage points: **negative is better for the policy being tested**. The responder is limited and these are not exact exploitability measurements.

## Results

| Root | Last claim ID | Root's next actor | Blueprint sample count | CFR+ iterations | Solve time | Δ responder seat 1 | Δ responder seat 2 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 60 | seat 1 | 5 | 100 | 3.7 s | −0.049 pp | −0.635 pp |
| 1 | 60 | seat 1 | 5 | 500 | 19.0 s | −0.049 pp | −0.684 pp |
| 1 | 60 | seat 1 | 5 | 2,000 | 72.8 s | −0.049 pp | −0.684 pp |
| 2 | 62 | seat 2 | 2 | 100 | 1.0 s | −0.073 pp | −0.012 pp |
| 2 | 62 | seat 2 | 2 | 500 | 4.8 s | −0.085 pp | −0.012 pp |
| 2 | 62 | seat 2 | 2 | 2,000 | 19.4 s | −0.146 pp | −0.012 pp |
| 3 | 62 | seat 1 | 1 | 100 | 1.0 s | 0.000 pp | −1.379 pp |
| 3 | 62 | seat 1 | 1 | 500 | 4.8 s | 0.000 pp | −1.453 pp |
| 3 | 62 | seat 1 | 1 | 2,000 | 20.1 s | 0.000 pp | −1.453 pp |
| 4 | 61 | seat 1 | 1 | 100 | 1.8 s | 0.000 pp | −0.293 pp |
| 4 | 61 | seat 1 | 1 | 500 | 9.5 s | 0.000 pp | −0.305 pp |
| 4 | 61 | seat 1 | 1 | 2,000 | 38.2 s | 0.000 pp | −0.305 pp |

The 2,000-iteration seat-2 responder changes have paired Monte Carlo 95% half-widths of about 0.211, 0.024, 0.348, and 0.119 percentage points for roots 1–4 respectively. Seat-1 changes are smaller; for root 2, the −0.146 pp estimate has a 0.096 pp half-width. These intervals describe deal/action sampling at the **chosen roots** and do not account for choosing only four roots.

The main observation is that a full-suffix solve can locally reduce the depth-one responder's score, but the available improvement at these four roots is small and appears almost entirely within the first 100 iterations. The 100-iteration solves took roughly 1–4 seconds on the RTX 3060. Extra iterations did little on three roots in the common-draw evaluation. That makes an on-demand resolver technically plausible at this late threshold, while giving little reason to expect large gains from more CFR+ iterations on the same exact late histories.

## What this does and does not establish

The earlier [reach study](2026-10-19_18-28-34_69_claim_reach_and_late_decisions.md) found that a blueprint seat gets a decision at claim ID 60+ in about 2.33% of self-play games. This sparse pilot covers only four particular public histories, observed in 0.09% of sampled self-play games. It does **not** estimate the improvement of a resolver applied to every late history, nor a whole-game gain against the responder. Different opponent play can also change which histories are reached and the private-hand ranges there.

The follow-up with the clearest value is an **on-demand resolver** invoked at the first eligible late decision, evaluated in whole games against the same depth-one responder in both seats. Start near 100 iterations, record wall time and conditional benefit by last-claim block, and compare against the frozen snapshot on paired deals. A simpler fixed-opponent [whole-game test against J](2026-10-19_21-11-16_69_claim_late_resolve_vs_j.md) was completed first; it did not establish a win-rate gain. For earlier histories, the full suffix quickly becomes expensive; that is where a depth limit with multiple opponent continuation policies and learned leaf values could replace the terminal suffix. Safety would require a separate root-value constraint or gadget, plus a check of value-model error. This pilot does not implement either safeguard.

## Follow-up: whole-game scoring cost and earlier cutoffs

A whole-game on-demand evaluator was implemented in `scripts/run_cfr69_online_late_resolve_eval.py`. It gives the depth-one responder the modified policy even at **hypothetical** late branches considered during search. This is necessary to measure the responder against the modified policy, but it means a game can require many local solves without actually playing through those histories. A five-paired-game VM benchmark took 66.8 seconds and solved 65 distinct late roots. The 1,000-game evaluation was paused at the user's request before a meaningful score accumulated; the VM and process state were retained.

The VM exposes 20 logical CPUs, whereas this evaluator's NumPy CFR+ work used roughly one core. Independent roots or game shards can be distributed across CPU processes. That should improve throughput but needs a measured 2/4/8-worker benchmark because workers duplicate policy caches and share the GPU for blueprint inference.

To quantify moving the exact terminal solve earlier, a single legal public prefix (last prior claim ID 24) was extended to each listed claim. The 100-iteration timing probe measured:

| Root last claim ID | Complete suffix states | Solve time on this VM | Blueprint self-play P(reach this claim or later) |
|---:|---:|---:|---:|
| 60 | 256 | 3.8 s | 4.26% |
| 59 | 512 | 7.8 s | 4.77% |
| 58 | 1,024 | 17.5 s | 5.16% |
| 57 | 2,048 | 32.7 s | 5.49% |
| 56 | 4,096 | 65.9 s | 6.20% |

These are wall times for one root and do not include the additional hypothetical roots queried by whole-game scoring. The reach values come from the earlier 100,000-game [reach study](2026-10-19_18-28-34_69_claim_reach_and_late_decisions.md). The timing roots are constructed legal histories sharing one prefix, not a representative sample of histories at each cutoff. The complete-suffix state count doubles for each claim moved earlier; moving far earlier will need a depth limit, a continuation model, or another abstraction rather than simply more workers. Raw timing data: [`cutoff100.json`](../../../artifacts/cfr69_online_late_resolve_20261019/cutoff100.json).

## Reproduction and artifacts

- Solver and sampling: `scripts/run_cfr69_late_resolve_pilot.py`
- Common-draw reevaluator: `scripts/reevaluate_cfr69_late_resolve_pilot.py`
- Raw solver/evaluation output: [`pilot_corrected.json`](../../../artifacts/cfr69_late_resolve_20261019/pilot_corrected.json)
- Frozen local policy bundle: [`pilot_corrected_policies.npz`](../../../artifacts/cfr69_late_resolve_20261019/pilot_corrected_policies.npz)
- Common-draw 8,192-game results, including paired standard errors: [`reeval_common8192.json`](../../../artifacts/cfr69_late_resolve_20261019/reeval_common8192.json)
- Seed 604069; claim IDs are zero-based. Solver output and policy bundle were copied from the VM and SHA256 verified (`30a69dca4d42529bbd030a037b27f584448d6d2812812f0aae623da0f0696a8b` and `9248c68a3936bb6e01c1194106781b04191174a30d15528f313daa7b0c355272`).

An earlier local solver version calculated reach from the wrong predecessor at multi-claim suffix histories. Its preliminary results were discarded; the corrected version above passed a local smoke run before this VM pilot. The rented VM remains running by request.
