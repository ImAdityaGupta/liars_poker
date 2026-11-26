# Minimum-raise prefixes against C4, C2, C1 and C3

## Question

Do these policies have weaknesses in later play that ordinary D1 fails to reach?
Force the attacker to make the smallest legal raise on its first **one or two
decisions**, then switch to the existing D1 attacker. A forced prefix may also
sacrifice too much value to be useful; stronger attacks are not guaranteed.

## Frozen policies

| Policy | Saved opening | Final opening updates | Later solves |
|---|---|---:|---|
| C4 | Full four plies + 1,048,576 extra edges | 4,096 | 512 updates, 4,096 extra edges |
| C2 | Full four plies | 4,096 | Same |
| C1 | Full two plies + 262,144 extra edges | 4,096 | Same |
| C3 | Same saved opening as C1 | 4,096 | 512 updates, **65,536 extra edges** |

C3 was added at the user's request. Comparing C1 with C3 isolates the effect
of spending more on later solves, which these forced prefixes aim to reach.
Its ordinary-D1 replay is checked before its first new scoring panel. The
existing live worker finishes intact; the amended queue uses C4, C2, C1, C3
at 32 per seat/prefix, followed by the same order to 128. Completed panels
are skipped and all previous scores remain.

These are the original [five-candidate policies](2026-11-24_03-35-00_five_frozen_matrix_search_candidates.md).
All use the same frozen projected continuation matrix and explicit CALL/M leaf
choice. They commit to their saved policy until its frontier, then use the
existing root-gadget handoff. No new opening is constructed or trained.

## Attacker definition

- Prefix length counts **attacker decisions**, not total game plies. An attacker
  playing P1 counts its initial opening as decision one.
- Minimum raise means the next legal claim in the existing claim ordering.
  It is independent of both private hands. At the top claim, CALL is forced.
- Once the prefix is complete, use the existing normalized actual-policy D1:
  evaluate each legal action against the defender's mixed next response, with
  the usual call cutoff, and repeat at subsequent attacker decisions.
- The attacker sees public history and its own hand. It does not see a sampled
  defender action, private hand or hidden iteration. These particular defenders
  expose their deterministic behavioral average, so no finite seed population
  is needed to represent their opening.
- The defender receives the genuine public history. Its saved policy and
  later-solving rules are unchanged; it is not informed of the forced-prefix rule.

## Measurement and execution

Evaluate both defender seats, with N=1 and N=2 as separate panels. Reuse saved
ordinary D1 (N=0) scores as the reference. First run zero-prefix probability and
whole-trajectory parity checks, followed by four trajectories per panel on the
GPU; then extend every panel to 32, followed by a second pass to 128 per panel.
This provides initial comparisons for all candidates before concentrating on
precision. Review timings before committing to further precision.

A trajectory integrates all compatible private-hand pairs and samples public
actions. Use the existing hybrid152 rollout action controls (256 rollouts,
coefficient one). Skip auxiliary rollouts at forced-prefix decisions: their
action correction is exactly zero. Public RNG and control RNG are separate.
Common public seeds permit paired comparisons; each marginal CI is also shown.
Negative controlled sample values are allowed and are not clipped.

Report defender P1/P2 win rates, 95% sampling intervals, and
`gap = 100% - P1 win% - P2 win%`. This is a score against a particular attacker,
not exact exploitability; a negative gap is possible. The forced attacker can
be weaker than ordinary D1. Do not describe its gap as automatically stronger.
Paired differences against D1 use matching seed indices; negative defender-win
differences mean the prefix attack was stronger on that seat.

Also record actual played decisions outside the saved opening, terminal ply,
and whether the forced prefix completed. D1's hypothetical sibling searches
are excluded from those path statistics. Every finished trajectory is saved
atomically; no scores or openings are lost on restart.

Efficiency: load compressed openings through the existing native bounded-memory
loader with hashes verified; share defender/D1 caches between prefix lengths;
batch D1 sibling queries through the existing evaluator. Each candidate runs in
its own process so memory is released between candidates. Existing comparison
queues remain paused. This is a finite study, with no automatic learner resume.

## Code and artifacts

- Attacker: `scripts/pbs_minraise_d1.py`.
- Runner: `scripts/run_pbs_minraise_d1.py`.
- Tests: `tests/test_pbs_minraise_d1.py` plus existing stable-D1 checks.
- VM: 61054688; artifacts under
  `/root/liars_poker/artifacts/pbs_sog_learning_lab_20261121/minraise_d1_20261125/`.
- Dashboard: existing port **18113** tunnel / remote **18813**.
- Compact results mirror: `docs/data/pbs_minraise_d1_20261125.json`; a local
  helper updates this report and figure from the dashboard while the finite
  study runs. No policy/checkpoint data are downloaded.

![Defender win rates against minimum-raise prefixes](../../figures/pbs_minraise_d1_20261125.png)

## Checks and observations

**02:32 UTC: the complete smoke passed and the finite production queue is
running.** All 12 panels completed four trajectories; those records are retained.
Queue order is C4, C2, C1 at 32 per seat/prefix, then the same order to 128.
Owner PID 320477; current command and progress are in `launch.json`/`status.json`.
The old comparison queues remain paused.

Eleven local and remote regression tests passed: N=0 parity, both seats and
prefix lengths, top-claim CALL, hand-independent prefixes, batched requests,
and the existing numerical D1 checks. For **all three candidates**, the first
saved ordinary-D1 trajectory was reproduced exactly in both seats, including
the control-variate score (six checks, all differences zero).

The first four-per-seat prefix smoke panels took 120.5 seconds of scoring for
C4, 122.9 seconds for C2, and 128.6 seconds for C1 (16 trajectories each,
combining both prefixes and seats). New later-game solves dominate slow trajectories; repeated cached
positions can finish in under 0.1 seconds. These are cold, very small timing
panels, so a linear extrapolation can overestimate the sustained cost.
Opening load/checksum time was about 75 seconds for C4 and 11 seconds for C2,
excluding model/metadata setup. No opening CFR work was repeated.

Small initial panels are smoke tests, not strength conclusions. In particular,
do not infer a ranking from their currently wide intervals.

<!-- LIVE_RESULTS -->

## Live results

Updated 2026-11-25T02:48:16Z. Defender win rates; intervals cover sampling uncertainty.

| Defender | Prefix | Trajectories P1 / P2 | P1 win [95% CI] | P2 win [95% CI] | Gap, pp [95% CI] |
|---|---:|---:|---:|---:|---:|
| C1 | 0 (saved D1) | 199 / 199 | 49.092% [48.192, 49.993] | 48.369% [47.638, 49.099] | 2.539 [1.379, 3.699] |
| C1 | 1 | 4 / 4 | 45.878% [42.049, 49.706] | 43.817% [39.490, 48.144] | 10.305 [4.528, 16.083] |
| C1 | 2 | 4 / 4 | 48.901% [45.001, 52.800] | 51.966% [46.763, 57.169] | -0.867 [-7.369, 5.635] |
| C2 | 0 (saved D1) | 853 / 853 | 49.860% [49.375, 50.345] | 49.818% [49.485, 50.151] | 0.322 [-0.266, 0.910] |
| C2 | 1 | 4 / 4 | 45.550% [39.902, 51.198] | 49.006% [44.740, 53.272] | 5.444 [-1.634, 12.522] |
| C2 | 2 | 4 / 4 | 51.555% [47.016, 56.095] | 47.270% [38.017, 56.523] | 1.175 [-9.132, 11.482] |
| C4 | 0 (saved D1) | 192 / 192 | 50.908% [49.962, 51.854] | 49.720% [49.058, 50.382] | -0.628 [-1.783, 0.527] |
| C4 | 1 | 29 / 29 | 48.690% [45.050, 52.330] | 48.010% [45.569, 50.452] | 3.300 [-1.083, 7.683] |
| C4 | 2 | 29 / 28 | 45.789% [41.190, 50.388] | 46.676% [43.869, 49.484] | 7.534 [2.146, 12.923] |

### Does the prefix reach later play?

| Defender | Prefix | Seat | Beyond saved opening | Mean terminal ply | Prefix completed |
|---|---:|---|---:|---:|---:|
| C1 | 1 | P1 | 100.0% | 6.00 | 100.0% |
| C1 | 1 | P2 | 25.0% | 4.50 | 100.0% |
| C1 | 2 | P1 | 100.0% | 6.00 | 100.0% |
| C1 | 2 | P2 | 75.0% | 5.75 | 100.0% |
| C2 | 1 | P1 | 100.0% | 6.00 | 100.0% |
| C2 | 1 | P2 | 25.0% | 4.50 | 100.0% |
| C2 | 2 | P1 | 100.0% | 6.00 | 100.0% |
| C2 | 2 | P2 | 50.0% | 5.25 | 100.0% |
| C4 | 1 | P1 | 86.2% | 5.72 | 100.0% |
| C4 | 1 | P2 | 27.6% | 4.66 | 100.0% |
| C4 | 2 | P1 | 86.2% | 6.93 | 96.6% |
| C4 | 2 | P2 | 53.6% | 5.93 | 100.0% |
