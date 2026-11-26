# Exact opening integration and gap interval audit

**20:47 UTC deployment update:** the user requested resuming refitted-policy
evaluation. Exact opening + fixed CALL baseline + suffix controls is now the
ordinary-D1 estimator, refreshed at64/128/256 games per seat. N=1/2 retain the
original scorer. Nineteen tests passed; a live43-games-per-seat refit replay
took35 seconds and reproduced all inside-opening controlled scores exactly.
The initial P2 tail has only3 observations; its normal interval remains
provisional. See the [refit execution log](2026-11-25_16-06-55_refitting_m_from_large_opening_and_pbs_conditioning.md).

## Question and current state

User requested pausing refitted-M evaluation to check why gap intervals are
wide and investigate exact integration of the saved opening. Refitted-M owner
339931 and scorer339718 were SIGSTOPped in memory at18:55UTC. No completed
trajectory, saved opening, matrix or in-memory later-search cache was deleted.
Pause receipt: `opening_precision_20261125/pause.json`.

## Gap calculation

Reported gap is `100 - P1 win% - P2 win%`, not the two-seat average loss.
Each seat has its own independent public RNG stream, offset by1,000,003.
For independent seat estimates, variances add. Thus the gap interval
half-width is `sqrt(P1_half_width² + P2_half_width²)`.

Historical8k ordinary D1: seat half-widths0.744622pp and0.469071pp give
approximately0.880pp gap half-width, or1.76pp total interval width. Dividing
by two would correspond to reporting half the gap, a different metric.
The code in `scripts/run_pbs_minraise_d1.py:summarize` uses this formula;
`scripts/run_pbs_sog.py:stats` uses sample standard deviation divided by
sqrt(number of independent public trajectories), then1.96. Private hand
pairs integrated within one trajectory are not independent observations.

These are approximate normal sampling intervals, not certified exploitability
bounds. Prefix attackers are different estimands; their scores cannot simply
be pooled, nor can the two distinct historical policies be pooled as one.

## Exact prefix estimator

Enumerate every positive-probability public branch while all needed defender
policy rows are available in the frozen opening. At an attacker decision,
D1 needs the defender reply to **every** legal raise. Stop before that
decision if any reply is outside the opening, even if a sampled game might
have ended there. This avoids inadvertently launching many later solves.

Maintain exact compatible-hand joint weights in factorized form, both own
reach vectors, and public branch probability. Sum all terminal CALL payoffs
inside the integrated region. Keep every remaining branch with its mass and
conditional ranges. There is no probability-mass pruning and no M estimate
assigned to the unresolved remainder.

Let `T` be the exact unconditional win contribution of terminated branches,
and `q` the exact unresolved mass. The win rate is `T + q * E[suffix win]`.
Sampling conditional on the frontier therefore has standard error
`q * SE[suffix win]`. A valid deterministic bracket is `[T, T+q]` regardless
of the unknown continuation. The first finite benchmark also reuses **raw**
outcomes from saved trajectories that entered that frontier. Their old
action corrections include the opening and must not be reused as suffix
controls. Normal intervals with few residual samples require caution; a
bounded-outcome Hoeffding half-width is additionally recorded.

## Implementation and validation

- `scripts/pbs_exact_opening.py`: vectorized frozen-row access, batched D1,
  float64 probability accounting, explicit unresolved frontier.
- `tests/test_pbs_exact_opening.py`: 12 checks passed on the5090: full tiny
  game enumeration, both seats/prefixes, legacy D1 action/value/tie parity,
  stopping before missing hypothetical replies, GPU/CPU parity.
- `scripts/run_pbs_opening_precision.py`: finite historical8k benchmark,
  both seats and prefixes0/1/2, batches16, three-minute integration cap per
  panel. A cap leaves an explicit frontier, preserving the estimator.
- Production solver files and frozen manifests are unchanged.

Finite worker340450 started after tests. Output:
`artifacts/pbs_sog_learning_lab_20261121/opening_precision_20261125`.
The production refit remains paused; this study does not resume it automatically.

## Results

All six panels completed. Integration itself took6.4s total after an81s
opening load. The first loader unnecessarily read gadget-bound arrays;
the follow-up loads only verified playable rows and metadata.

| Defender | Attacker prefix | Exactly terminated probability | Integration seconds | Saved games entering remaining frontier |
|---|---:|---:|---:|---:|
| P1 | 0 | 39.567% | 1.209 | 194/320 |
| P1 | 1 | 3.928% | 0.156 | 305/320 |
| P1 | 2 | 11.142% | 0.321 | 285/320 |
| P2 | 0 | 91.792% | 2.615 | 24/320 |
| P2 | 1 | 55.085% | 1.552 | 159/320 |
| P2 | 2 | 29.680% | 0.551 | 212/320 |

These percentages differ from *played games ending inside the opening*:
D1's hypothetical replies can require later solves even if the eventual
played path terminates inside the opening. This is especially important for P1.

Naively replacing the old controlled estimator with exact opening plus raw
saved suffix outcomes **worsens** precision. Ordinary-D1 P1 half-width becomes
2.153pp versus0.745pp; P2 becomes1.073pp versus0.469pp. This does not reject
integration: it shows that we must retain the existing variance reduction.

### Combining integration with suffix-only controls

`scripts/replay_pbs_opening_controls.py` replays only opening action controls
using each saved trajectory's original auxiliary RNG seed. It subtracts that
opening correction from the saved controlled score, leaving the correction
after the integration frontier. No new policy solves or full games are run.
For trajectories ending before the frontier, the replay must reproduce both
the original terminal score and the entire controlled estimator. Public action
sampling is also checked against the original trajectory at every replayed step.
Two extra replay tests bring the CPU/CUDA suite to14 passing checks. A float32
toy-provider mismatch was caught by those tests and fixed with an explicit
float64 D1 conversion before launch; production row providers already returned
float64. The first replay stopped after its successful P2/D1 panel because the
optional full-range frontier cache for N=1 exceeded its200MiB save cap. The
restart recomputed the cheap frontier directly and reused the completed panel.
Worker341123 completed all six panels; no policy search or game was repeated.
Every wholly integrated saved game's public actions, raw outcome and complete
controlled outcome were reproduced, with **zero observed control replay error**.

### Final refinement: integrate a cheap frontier baseline, sample its error

The suffix-only estimator still loses useful between-frontier variance
reduction. For any fixed public-state baseline `b(h)`, calculate
`A = T + sum_h frontier_mass(h) * b(h)` exactly. The new estimator is
`A + q * mean(suffix_controlled_score - b(sampled_frontier))`.
The baseline can be inaccurate without changing the expected score: its full
weighted mean is added and its sampled value is subtracted. These baselines
are evaluation controls, not replacement policy leaves or attacker values.

Two cheap, pre-existing functions were evaluated: unconditional immediate CALL,
and the original frozen CALL-or-M leaf game. Both use the actual compatible
hand posterior at each frontier. `scripts/screen_pbs_opening_baselines.py`
completed all six panels at19:20:55UTC. Sixteen CPU/CUDA correctness tests
passed, including comparison of baseline integrals with explicit pairwise
payoffs. There were no new scored games and no continuation solves.

**95% interval half-widths in percentage points, same320 saved games/seat:**

| Defender | Prefix | Existing controls | Exact prefix + suffix controls | Plus integrated CALL baseline | Plus integrated CALL/M baseline |
|---|---:|---:|---:|---:|---:|
| P1 | 0 | 0.745 | 1.041 | **0.501** | 0.556 |
| P1 | 1 | 0.893 | 0.830 | 1.231 | **0.810** |
| P1 | 2 | **0.996** | 1.164 | 1.441 | 1.551 |
| P2 | 0 | 0.469 | 1.026 | **0.110** | 0.107 |
| P2 | 1 | 0.786 | 0.941 | 0.550 | **0.450** |
| P2 | 2 | 0.921 | 1.007 | 1.018 | **0.764** |

For ordinary D1, using **CALL for both seats** gives approximately P1 49.892%,
P2 50.086%, gap0.023pp. Gap half-width falls from0.880pp to0.513pp, equivalent
to approximately2.94x the sample count at the old empirical variance. P2
alone has roughly18x lower estimated variance. These are diagnostic normal
intervals: only24 of the saved P2 trajectories entered the unresolved frontier,
so independent confirmation is appropriate before treating the projected gain
as stable. The low approximate-attacker gap does not certify low true
exploitability. We have not replaced the dashboard's historical estimator.

This result supports exact integration **together with** an integrated frontier
baseline, especially for ordinary D1. It does not support replacing every panel
with the same estimator: P1 against N=2 remains better with existing controls.
Future direct conditional-frontier sampling could avoid repeatedly scoring
opening-terminal trajectories, but its cost/precision has not yet been timed.

Saved source summaries: `summary.json`, `controlled_summary.json`,
`baseline_summary.json` under `opening_precision_20261125`. Compact initial
and final reports are mirrored locally as
`artifacts/opening_precision_summary_20261125.json` and
`artifacts/opening_precision_baselines_20261125.json`.

**End state:** all finite study workers finished; refit owner339931 and
scorer339718 remain paused in memory as requested. No automatic resume.
