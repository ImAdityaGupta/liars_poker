# Mu11 versus M10: matched final review and GPU release

**Subsequent action, 27 October:** With explicit user approval, **57859537 was
destroyed**, verified absent from Vast. The compact laptop archive remains;
unarchived continuation columns would need rebuilding for future meta iterations.
Rho **55757575** continues, with its dashboard restored at **http://localhost:18801**.
The stop/preservation account below describes the preceding handoff stage.

## Question and decision

Does changing P1's frozen later play from B to S, then relearning its first two
decisions through the mu loop, produce a useful improvement over M10+B? Is
continuing mu overnight worth a second GPU?

**Mu11 has a small positive advantage in this matched replay, but the late mu
trajectory is flattening.** Preserve it as a P1 candidate and pause mu; leave rho
on the original GPU. This is evidence about the measured attacker family, not
an exact-exploitability result or proof that S's suffix alone is better.

## Matched whole-game evaluation

All numbers are **P1 win percentages**, higher is better. Each cell uses
**524,288 deals**, seed `202610271`, batch 4,096. The policies receive identical
deals and per-turn random draws. CALL probabilities are integrated exactly;
conditional raises are sampled. Brackets are 95% sampling confidence intervals.

| Attacker/opponent | M10+B (6k final) | Mu11+S (4k final) | Paired mu11 minus M10, percentage points |
| --- | --- | --- | --- |
| Own full receding D1 | 48.9995% [48.8779, 49.1210] | **49.2488% [49.1290, 49.3687]** | **+0.2494 [+0.1292, +0.3695]** |
| Optimized first P2 response + own full D1 thereafter | 48.8243% [48.7035, 48.9452] | **48.9804% [48.8603, 49.1005]** | **+0.1561 [+0.0275, +0.2846]** |
| Fixed B2 | 50.1934% [50.0905, 50.2962] | **50.2924% [50.1910, 50.3938]** | +0.0991 [+0.0309, +0.1673] |
| Fixed J2 | 52.9169% [52.8187, 53.0151] | **53.0245% [52.9274, 53.1216]** | +0.1076 [+0.0409, +0.1743] |

The paired difference interval is the appropriate comparison; overlapping
individual intervals do not imply an insignificant difference. The small positive
optimized-start result supports retaining mu11, but is not a large breakthrough.

The optimized attackers were **reused**, not rebuilt. M10 uses `first_one` from
the two-reply audit's `attacker.npz`; mu11 uses its completed responder column's
`p2_first_optimized.npy`. Each then follows full D1 targeted to its own composite
policy, including its correct early tables and later neural suffix. The saved
attackers had different construction budgets/methods (M10's range-sampled audit
versus mu's full leaf table); matched replay does not eliminate that approximation
difference. These CIs exclude attacker-construction noise and missed exploits.

No new continuation column, CFR solve, or stronger attacker was constructed for
this comparison. The existing evaluation path was reused through
`scripts/evaluate_cfr69_mu_release.py`. The four D1/optimized-D1 replays took
**93.6 / 130.2 / 125.2 / 142.2 seconds** respectively; each fixed-policy cell took
about **1.3–1.5 seconds**. Total measured replay time was about **8.3 minutes**.

Earlier M10 values, including the 65,536-game optimized-first estimate of
48.498%, used other random samples. They remain historical observations; use
this fresh matched panel for the mu11/M10 comparison. The 48.8243% here is an
optimized-first score, coincidentally close to M10's older 48.8246% ordinary-D1
score; those are different tests.

## Late mu trajectory

The following are the original **65,536-game** optimized-first + own-D1 scores,
not additional high-precision replays. Their usual CI half-width is about 0.34
percentage points, so small adjacent differences should not be interpreted as
reliable gains.

| Final policy | P1 win rate | CFR+ updates |
| --- | ---: | ---: |
| Mu05 | 48.8518% | 2,000 |
| Mu06 | 48.7414% | 2,000 |
| Mu07 | 48.7498% | 2,000 |
| Mu08 | 48.7898% | 4,000 |
| Mu09 | 48.9401% | 4,000 |
| Mu10 | 48.8931% | 4,000 |
| Mu11 | 48.9488% | 4,000 |

Recent full responder columns took about **24 minutes**, and 4k CFR solves about
**12–16 minutes**: roughly **40 minutes per meta iteration**, with evaluation on
top. The largest improvement arrived much earlier, at mu02. The late trajectory
does not establish a worthwhile improvement rate from keeping another GPU busy.

## Pause and preservation

By the time the shutdown request was inspected, **mu12 had also completed its
4k solve and ordinary evaluations** and begun its responder column. Those results
are retained. Mu12's original ordinary-D1 score is **49.1293%
[48.7899, 49.4686]**, at 65,536 games; it has no completed optimized-start score.
Do not treat it as a demonstrated improvement over mu11.

Only the mu runner and its child workers were stopped. The runner is marked
`paused`, with `STOP_AFTER_STAGE` retained. The latest checkpoint loads at update
4,000; **2,528 completed mu12 continuation rows** passed their saved block hashes.
Incomplete blocks can be recomputed by the existing resume path. No remote data
was deleted. The protected rho instance is **55757575**.

Laptop destination: `artifacts/cfr69_mu_archive_20261027/`.

- Corrected compact backup: **383,435,874 bytes (365.67 MiB)**,
  `mu_snapshots_logs_resume.tar.zst`. It stays compressed on the laptop.
- Payload: **2,199,883,738 bytes (2.05 GiB), 553 files**: final mu01–mu12
  snapshots, latest mu12 solver checkpoint, logs/results, small run metadata,
  initial S prefix and the S neural suffix required to play the policies.
- Continuation arrays, intermediate snapshots, older solver checkpoints and
  smoke-test artifacts remain on the VM. Resuming training requires those
  remote columns or rebuilding them; playing saved final policies does not.
- Archive SHA-256:
  `42707efd55d50a01db08604a067fa7ddb70272e162a3fa273b0fe2e2477f1da7`.
- The local README gives playable paths and recovery instructions. Verification
  uses a bounded-buffer archive checksum, without loading or unpacking the large
  checkpoint on the laptop. Stop evidence is saved alongside the archive.

An initial overbroad 831 MiB archive included extra dependencies and thousands of
continuation markers. Its attempted bulk extraction/verification caused laptop
memory pressure and was abandoned. Following the user's correction, the backup
was narrowed to the files above and kept compressed. This was an archival-process
mistake, not a training or policy-data failure; the VM's originals are untouched.

**Completed:** instance **57859537 is stopped**, verified `actual_status: exited`.
The compact download passed its SHA-256 check; the superseded archive and partial
unpacking were removed from the laptop. Its disk is retained and storage charges
continue. The original rho instance **55757575 remains running**. Mu dashboard
18802 is intentionally offline. Stop evidence is in `instances_after_stop.json`.

## Evidence

[Matched score JSON](../../data/cfr69_mu11_m10_matched_20261027.json).
The [main mu experiment](2026-10-26_20-20-33_69_claim_mu_frozen_hybrid_suffix.md)
contains the algorithm, seed menu, frozen suffix and schedule history.
The [M10 attacker report](2026-10-26_22-14-19_69_claim_two_optimized_p2_decisions.md)
documents how its saved optimized first response was constructed.
