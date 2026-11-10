# Showdown rank six: tighter saved-attacker evaluations

**Scope correction:** User requested only **Mu11+S1, M10+B and R06+B**.
Rho and standalone S2 evaluations were removed before any of them started.
The completed R06 optimized replay was preserved during the queue handoff;
its unfinished direct-D1 replay restarted.

## Purpose

Narrow sampling confidence intervals for the 4v4 policies in the
[Showdown tracker](../../explainers/showdown_rank6_progress.md). Reuse the saved
optimized attackers and existing batched GPU evaluators; no continuation tables
or optimized early strategies are rebuilt.

## Evaluation panel

| Target | Tests | Games per test |
| --- | --- | ---: |
| R06+B | Optimized first two P1 decisions + own D1; ordinary own D1 | 524,288 |
| M10+B | Saved optimized first P2 decision + own D1 | 1,048,576 |
| Mu11+S1 | Same | 1,048,576 |

All use seed `202610279` and batches of 4,096. Calls are integrated exactly;
deals and conditional raises are sampled. M10/Mu11 use matched randomness and
retain per-deal samples to calculate the paired difference interval. These are
new replay samples, not additional independent training runs. Confidence
intervals exclude attacker-construction noise and undiscovered exploits.

All rho policies and standalone S2 are outside this panel. Existing 524k direct-D1 P1 scores remain available; this
panel concentrates extra P1 work on the stronger optimized-start test.

## Operation and outputs

Launched on original 5090 instance **55757575**, tmux session
`showdown_precision_selected` (handoff from `showdown_precision_20261027`). The runner pauses rho only in a resumable column
stage, preserves completed blocks and resumes rho automatically after the panel
(also on evaluation failure). No rental or deletion is involved.

- Runner: `scripts/run_showdown_precision_20261027.py`.
- VM results: `artifacts/showdown_rank6_precision_20261027/`.
- `status.json` identifies the active target/test; each target/test has
  `progress.json`, `metrics.json` and a separate log.
- `summary.json` contains all scores and the paired Mu11-minus-M10 interval.
- `pause.json` records the interrupted rho process tree and prior stage;
  `rho_resume.json` records the eventual restart attempt.
- Rho dashboard scores remain unchanged. Training dashboard: **http://localhost:18801**.
- `queue_override.json` records the narrowed scope and handoff. The previous
  orchestrator was terminated; completed metrics are reused. Replacement PID
  **1193889** runs four tests for the three requested policies.

Mu11's seven required files were streamed out of the laptop's compact archive
into a **19 MB** transfer. Only its policy, saved attacker and small configs were
restored on the VM; no training checkpoint was unpacked. The initial ten jobs passed
input-existence checks, and the P1 evaluator's imports/CLI check passed.
The corrected queue contains four tests across the three requested policies.

**Status: complete.** All four tests finished. Rho automatically resumed
`column_d1_rho03`, runner PID **1194703**, with its saved blocks preserved.

## Completed higher-sample results

| Target/test | Games | Target win rate [95% sampling CI] |
| --- | ---: | --- |
| R06+B, optimized first two P1 decisions + own D1 | 524,288 | **48.0383% [47.9192, 48.1575] P2 wins** |
| R06+B, ordinary own D1 | 524,288 | **48.6623% [48.5493, 48.7752] P2 wins** |
| M10+B, optimized first P2 decision + own D1 | 1,048,576 | **48.6632% [48.5778, 48.7487] P1 wins** |
| Mu11+S1, optimized first P2 decision + own D1 | 1,048,576 | **48.9085% [48.8236, 48.9934] P1 wins** |

[Complete replay metrics](../../data/showdown_rank6_precision_20261027.json).
The matched **Mu11-minus-M10 difference is +0.2452 percentage points
[+0.1541, +0.3364]**. This supports a small advantage for Mu11 against these
attackers. The previous matched panel estimated +0.1561 points; both intervals
support the same qualitative conclusion. The saved M10 and Mu11 early attackers
had different construction approximations, unchanged by this replay.

R06's optimized attacker removes about **0.624 percentage points** relative to
ordinary D1's point estimate. Its optimized-test CI half-width shrank from about
0.337 to **0.119 points**. The P1 optimized-test half-widths are now about
**0.085 points**, versus about 0.12 in the earlier 524k panel. These are
conditional sampling intervals, not bounds on exact exploitability.

Measured evaluator times: R06 optimized **389.8 s**, R06 direct **82.3 s**,
M10 optimized **372.9 s**, Mu11 optimized **370.8 s** (20.3 minutes total,
excluding startup and the interrupted direct replay during queue correction).
