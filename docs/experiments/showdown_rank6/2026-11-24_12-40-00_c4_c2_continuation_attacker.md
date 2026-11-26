# C4 and C2: optimized opening with actual D1 continuations

## Question

Does optimizing an attack across the saved opening reveal weaknesses that the
ordinary one-step responder misses? Compare frozen C4 and C2 in both seats.
The previous C4/hybrid152k match and five-candidate own-D1 top-ups were paused
in memory at 12:36 UTC on 24 November. They resume **only after this evaluation
finishes**, not after implementation or smoke checks. All scores and openings
are retained.

## Attacker construction

1. Load the exact saved defender opening; do not repeat its CFR solve.
2. Propagate defender hand reach once and optimize attacker actions by a
   backward pass. Each action is compared **after** integrating the defender's
   hidden hand. The attacker is a pure strategy conditional on its own hand.
3. Give the attacker a D1 handoff option at its decision immediately before an
   uncovered defender reply. Thus it can still raise outside the saved tree via
   its real D1 continuation; it does not assume the defender will CALL there.
4. Select a limited set of attacker-turn handoffs by reach, with a 20% legal
   exploration component. At these handoffs, play actual
   receding D1 against the actual frozen defender, including its later resolves.
5. Store one continuation vector over attacker hands per exit. The defender
   reach and deck compatibility determine the opponent posterior; attacker
   reach is excluded from this reusable conditional value.
6. Re-optimize, select another set of exits, and freeze the resulting attacker.

This is a **sparse approximation** to optimized-opening + D1, not an exact
full-game best response. Unmeasured attacker exits use CALL as their construction
proxy, but play D1 in the real game. Explicitly optimized raises use known
defender responses; D1 handoff covers the moves beyond that region. For C2 as
P1, this generally means optimizing P2's first response and using actual D1
from its second response. As P2, C2 exposes both early P1 decisions for explicit
optimization. C4's expanded branches allow additional explicit decisions.
Sampling noise can
affect the constructed attacker; independent scoring determines its strength.
The learned M matrix is never substituted for a measured D1 continuation.

## Scoring and precision

Construction and scoring have separate random streams. Once frozen, integrate
all terminal outcomes inside the saved opening exactly. Compute the exact
probability of reaching each frontier and sample directly from that conditional
distribution. A scored sample is

    attacker score = exact opening-with-CALL score
                   + P(reach frontier) * (actual continuation - CALL baseline).

This is unbiased for the frozen attack with its actual D1 suffix. It spends no
rollouts on opening games whose results are already exactly known. Each suffix
also uses exact one-action/CALL control variates and integrates all compatible
hands. Report defender P1/P2 win percentages, sampling 95% CIs, and the signed
gap `100% - P1 win% - P2 win%`. This remains an attack-based lower bound, not a
certificate of equilibrium. CIs do not describe attacker-construction error.

## Implementation and checks

- `scripts/pbs_continuation_opening_attack.py`: reusable reach, sparse leaf
  corrections, pure backward optimization, frontier distribution, vector rollouts.
- `scripts/run_pbs_continuation_attack.py`: atomic construction records, frozen
  attacker export, independent scoring, progress publication.
- Sixteen local checks passed: both seat orientations, independent exact recursion,
  fixed-policy evaluation, blocker zeros, no hidden-hand maximization, and
  unbiased controlled rollout vectors against an exhaustively enumerated game.
- Existing restricted-opening attacker tests remain unchanged. Full-size GPU
  timing and checks follow before choosing the production rollout budget.

## Running log

- 12:36 UTC: paused match owner 303093 and scorer 303094; original own-D1 worker
  299034 remains paused. No policy arrays or result files deleted.
- Implementation: the existing frozen defender solver files were not modified;
  new attacker/scorer code is isolated from the saved policy identities.
- The first C4-P2 pilot: four measured exits, eight rollouts/exit, 16 independent
  frontier samples. Construction took 101 s; scoring took 111 s. Frontier mass
  was 32.36%. Its broad CI is a timing check, not a policy-strength conclusion.
- A deliberately unrestricted CALL-at-defender-frontier variant was rejected:
  it predicted roughly 29% C2 P1 wins, but actual continuations were radically
  worse for the attacker. Four roots took 257 s to label. This exposed an
  optimistic proxy problem, not a defect in the old C2/C4 evaluation numbers.
  The final implementation uses **attacker-turn D1 handoffs** instead.
- Regret transfer optimization: one representative actual suffix/D1 query fell
  from 12.13 s to 10.90 s. Defender probabilities were bitwise identical and D1
  choices identical. No update budget, growth budget or precision was reduced.
- Added an exact shortcut: when CALL wins for every supported attacker hand,
  D1's clipped values and CALL-first tie rule imply CALL. Skip hypothetical
  defender solves in that case. Tests cover both seats.
- Two-worker full-size smoke checks are testing GPU concurrency before launch.

## Finite production schedule

Planned per defender/seat: two construction passes, 32 new handoffs per pass,
32 controlled public rollouts per handoff, followed by 512 independent frontier
samples. Reuse all cached openings. C4 P1/P2 first, then C2 P1/P2, with two workers
if the concurrency smoke passes. Save every continuation vector, frozen attack,
and scoring sample atomically. A completed panel can be extended without
rebuilding its defender opening or changing its attacker.

The owner resumes the previous C4/hybrid152k match only after all four panels
are complete; that match in turn resumes the original own-D1 top-up queue.
An error does **not** trigger an early resume. Dashboard: localhost:18813, new
“C4 / C2: optimized opening + actual D1 continuation” panel.

Results and measured costs will be appended here.

## Launch verified — 13:16 UTC

The finite queue is running on VM61054688. Owner306576; initial workers306577
(C4 P1) and306651 (C4 P2). Both loaded the saved opening and entered actual
continuation construction; the first production C4-P1 root completed in12.30s
with32 rollouts and two new defender solves. GPU utilization was100%, total
GPU memory13.3GiB, disk free44GiB. C2 P1/P2 are queued next.

All33 combined correctness checks passed. The final two-worker handoff smoke
completed both panels. Those four-game scores are deliberately not used as
strength evidence. The live dashboard passed a browser check: the new four
panels and all five historical candidate rows are present, axes are labelled,
zoom is enabled, and no JavaScript errors were reported.

The three prior evaluation processes were verified stopped. The completion
gate checks the saved sample count for every new panel before resuming them.
Frozen attacker arrays have their own SHA256 identity and are loaded unchanged
when resuming scoring. The report receives result tables from the queue owner
as production panels finish.

## Interpretation and construction audit — 24 November 15:29 UTC

The completed C4 evaluation is **stronger than ordinary D1 in both seat point
estimates**. Every number below is the **defender's** win percentage; lower
means the attacker does better. These are independently scored attacks,
not a paired comparison.

| C4 seat | Ordinary D1 (192/seat), 95% CI | New opening + D1 (512/seat), 95% CI |
|---|---:|---:|
| P1 | 50.908% [49.962, 51.854] | 49.539% [48.535, 50.543] |
| P2 | 49.720% [49.058, 50.382] | 48.561% [48.021, 49.101] |

The signed attack gap rises from **−0.628 pp [−1.783, 0.527]** to
**1.900 pp [0.760, 3.039]**. Thus the earlier near-zero D1 estimate did not
establish equilibrium. The new result still measures a restricted attack,
not exact exploitability.

There is a different, genuine shortfall: the constructed attack against C4-P1
predicted only **46.642%** defender wins, whereas independent scoring gives
**49.539%**. Against C4-P2, prediction and scoring agree much better:
**48.401%** versus **48.561%**.

Read-only inspection of the saved construction labels and scoring records found:

- Each attack measured 64 handoffs, with 32 public rollouts per handoff. The
  backward pass maximizes over those noisy conditional per-hand values.
  This can select optimistic estimation errors, just as optimizing noisy leaf
  values can hurt a policy solve.
- Averaging across measured handoffs, the marginal-weighted mean **per-hand
  standard error** of continuation labels was 9.25 pp against C4-P1 and
  4.64 pp against C4-P2. These are label diagnostics, not whole-game CIs.
  Before clipping to [0,1], estimates fell outside those bounds for an average
  3.57% and 2.36% of the conditional hand probability mass, respectively.
- Only 337/512 scored handoffs against C4-P1 and 239/512 against C4-P2 had
  measured construction values. This estimates 65.8% and 46.7% coverage of
  **reached handoff probability**, respectively. The remaining construction
  values were CALL proxies even though actual execution follows D1 there.
  The raw counts of reachable exits (43,047 and 75,612) are not themselves
  measures of missing probability mass.
- This optimizer does not start from the ordinary D1 policy and guarantee an
  improvement. It optimizes a different approximate early-game objective;
  independent scoring is essential. Increasing evaluation samples reduces
  score uncertainty but cannot repair a poorly constructed attacker.

These observations support noisy maximization and incomplete continuation
coverage as explanations for the prediction gap; they do not isolate their
individual causal contributions. No new solver or evaluation jobs were
launched for this audit. Existing C2 evaluation continues: P1 had 266/512
samples, 49.819% [48.883, 50.755], while P2 was still building continuations.
That partial C2 result does not establish an improvement over ordinary D1.

The next construction improvement should preserve a D1 fallback and compare
deviations using better-supported continuation estimates, rather than assume
a deeper surrogate automatically yields a stronger attack. All original
evaluations remain subject to the existing completion-gated resume schedule.
Audit utility: `scripts/read_pbs_continuation_attack_review.py` (CPU only).

<!-- CONTINUATION_ATTACK_RESULTS -->
## Production results (automatically updated)

| Defender | Seat | Independent continuations | Defender win rate, 95% CI |
|---|---|---:|---:|
| C4 | P1 | 512 | 49.539% [48.535, 50.543] |
| C4 | P2 | 512 | 48.561% [48.021, 49.101] |
| C2 | P1 | 159 | 49.652% [48.423, 50.881] |

C4 attack gap: **1.900 pp [0.760, 3.039]**.

Sampling intervals are conditional on the frozen constructed attacker; this is not exact exploitability.

## Saved C4 opening coverage and cost audit — 24 November

Read-only CPU analysis of the saved public action paths, using the saved
opening's node index and action-row counts. No games were rerun and the
current precision queue was not changed. A later policy is needed when C4
actually acts at a history without an opening action row; a cache hit still
counts. This avoids confusing `new_solves == 0` with staying in the opening.

| Opponent | C4 seat | Saved public trajectories | Any real decision outside opening | C4 itself needs a later policy |
|---|---|---:|---:|---:|
| Ordinary own-D1 | P1 | 192 | 64 (33.33%) | 64 (33.33%) |
| Ordinary own-D1 | P2 | 192 | 12 (6.25%) | 2 (1.04%) |
| Hybrid152k | P1 | 157 | 82 (52.23%) | 82 (52.23%) |
| Hybrid152k | P2 | 157 | 82 (52.23%) | 44 (28.03%) |

These are sampled frequencies, not exact probabilities; hands are integrated
within each public trajectory. Against D1, P1's first uncovered decisions were
at ply5 in63 trajectories and ply7 in1; P2's two were at ply6. An opponent can
CALL at an uncovered history before C4 needs another decision, explaining the
difference between the last two columns. D1 may also query hypothetical later
defender decisions even in a game that finishes inside the opening.

This is opponent-dependent coverage, not a guarantee that a stronger attacker
cannot reach later play. Scores still evaluate complete games. Rare realized
handoffs make a score less informative about suffix quality under that
particular opponent, without invalidating the whole-game estimate.

Saved optimized-opening attacker timings (RTX5090; the two seat workers ran
concurrently, so these are observed panel times, not isolated benchmarks):

| Defender seat | Construction, including setup | Scoring 512 frontier continuations | Total panel time |
|---|---:|---:|---:|
| C4 P1 | 67.2 min | 55.8 min | 123.0 min |
| C4 P2 | 28.2 min | 49.5 min | 77.7 min |

Ordinary D1's192 whole-game public trajectories recorded20.0min for C4 P1
and2.1min for C4 P2, excluding opening construction. These are different
sample designs and precision levels, so their timing ratio is not an
equal-precision speed comparison. The optimized scorer integrates its saved
prefix exactly and samples only D1 handoffs. Its exact probability of such a
handoff is58.55% against C4 P1 and41.63% against C4 P2; this attacker-turn
cutoff is distinct from the actual C4-policy handoff counted above.

Audit utility: `scripts/read_pbs_c4_opening_coverage.py`. It reads metadata and
JSON scores on CPU and neither loads the full policy arrays nor invokes CUDA.
