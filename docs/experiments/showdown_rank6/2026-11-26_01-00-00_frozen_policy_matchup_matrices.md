# 5v5 frozen-policy matchup matrices

## Consolidated plot: historical and current policies

The [all-policy matrix](2026-11-26_06-00-00_all_frozen_policy_matrix.md) combines
the eight historical policies with C2, C4, G100, G50, G0, **2x2_50**, and the separate
six-ply snapshots **S6-2580 / S6-4685** (added 1 December). **H074, H152 and
A011 are first.** It refreshes when complete new score blocks arrive; blank
cells remain untested. [Zoomable SVG](../../figures/pbs_all_frozen_matrix_20261126.svg).

![Consolidated balanced win rates and 95% confidence intervals](../../figures/pbs_all_frozen_matrix_20261126.png)

## Purpose and scope

**27 November22:58UTC focus:** only **2x2_50 vs G0 and G50** continue
indefinite top-ups, from264 trajectories per seat each. G100/H152/A011
scores remain visible but are paused. This supersedes the broader queue below.

**27 November16:24UTC schedule:** head-to-head scoring now has the GPU.
2x2_50 versus **G50, H152, G100, G0 and A011** runs indefinite top-ups in
both seats, with eight-index cohorts and cumulative targets increasing by64
per seat. No256-sample stopping limit remains. The attacker panel is paused
with completed scores retained; it no longer delays these matches.

**27 November addition:** `2x2_50` names the [new richer-continuation candidate](2026-11-27_04-40-00_final_continuation_g50_candidate.md). Its G50/H152 results are merged into both matrices after complete sampling cohorts. At the user's request, **G100, G0 and A011** are now added to the next scheduled matchup stage, with eight-trajectory previews followed by64/128/256 trajectories per seat. Saved scores and openings are reused; A011's private opening draws are cached for reuse across top-ups. Other cells stay unplayed.

**26 November update:** the broad campaign below is now narrowed. Six selected
pairs are extended to 128 public trajectories per seat, then the queue moves to
G0. C2 and the other existing comparisons receive no further games; their saved
results remain in both matrices. See **Focused allocation and G0** below.

Pause the own-D1/minimum-raise scoring campaign and compare complete frozen
policies directly. The four candidates are C2, C4, G100 and G50; references
are A011 and H152. Score all eight candidate/reference pairs and all six
candidate/candidate pairs, in both seats. The existing A011/H152 confirmation
result is retained and explicitly marked historical. No self-play is scheduled.

The [older eight-policy matrix](2026-11-16_20-45-00_5v5_baseline_neural_matrix_extension.md)
remains the archive for H074, L030, B005, CALL4, HALF0 and N006. This report
focuses on the six policies relevant to the new comparison.

Dashboard: [localhost:18113](http://localhost:18113/). The local Markdown
matrices refresh every 45 seconds from the saved GPU results. Earlier attacker
scores remain available at `/gadget`; their queue is paused with progress intact.

## Exact policy identities

| ID | Opening and continuation | Later play |
|---|---|---|
| C2 | Saved uniform four-ply opening, 4,096 updates; original projected M | Commit to frontier; 4,096 extra edges and 512 updates; original gadget |
| C4 | Saved four-ply + 1,048,576 extra edges, 4,096 updates; same original M | Same later settings as C2 |
| G100 | Saved refitted-M opening, 3,121,385 edges, 4,096 updates | Commit to frontier; 65,536 extra edges, four growth stages, 1,024 updates; original gadget |
| G50 | **Exactly G100's opening and M** | Same later compute; 50/50 gadget-enter/reference-range mixture |
| G0 | **Exactly G100's opening and M** | Same later compute; forced entry at the previous plan's opponent reference range, gadget weight zero |
| 2x2_50 | Fixed 2-by-2 continuation-game bank fitted on512 PBS/claim; uniform4 +2,097,152 extra edges, 3,121,387 total,8,192 updates | Commit to frontier;65,536 extra edges,1,024 updates;50/50 gadget mixture |
| A011 | Frozen historical round-11 neural search model and archived solver | Original 4,096/2,048/512 regional update schedule; private linearly sampled iterates and whole-block commitment |
| H152 | Published hybrid at 152,000 training updates | Saved early tables plus neural suffix; no online search |

**G100 is not the original-M large opening at 8,192 updates.** That is a
separate policy, preserved in the [large-opening report](2026-11-25_07-30-00_large_opening_overnight.md),
and is not silently substituted into this matrix.

G50/G100 isolates the later handoff change. C2/C4 isolates the saved opening
expansion recipe. Comparisons across the C and G families also change M, later
compute and opening construction, so they do not isolate any single mechanism.

## Scoring, precision and efficiency

- Enumerate all compatible private-hand pairs within each sampled public
  trajectory. Public trajectories, not hand pairs, are the independent units.
- Use independent H152-versus-H152 rollouts as action control variates, with
  **1,024 rollouts and fixed coefficient one**. Also retain the raw score and
  nested 256-rollout control as diagnostics. No fitting on the reported games.
- Controls may use both hands for scoring. Playing agents never receive the
  actual joint posterior, the opponent's hand, or A011's private iterate draw.
- Reuse all existing candidate openings. Verify hashes while loading. Opening
  probabilities and handoff bounds load lazily, and G50/G100 share the same
  in-memory opening. Reuse deterministic later solves by public history.
- Batch public trajectories, deduplicate policy queries, bound rollout batches,
  and collect A011 requests across all four opponents and both seats.
- For A011, one full opening pass retains the first two plies of requested
  private iterates and the remaining two plies below the actual sampled prefix.
  This preserves the same sampled four-ply block. Its internal beliefs use its
  own belief-policy rows throughout. An archived two-pass extraction is the
  correctness reference. There is no replacement by a small seed population.
- Prepare/cache A011 opening rows in fixed 128-index pools. Smaller evaluation
  checkpoints reuse that pool; no root rebuild per opponent or checkpoint.
  Cache only the requested public subtrees, losslessly compressed on disk.
- Save every completed trajectory atomically. Official matrix cells publish
  only after a complete predeclared sample block in both seats, avoiding the
  bias of reporting only the games that happened to terminate quickly.

Coverage targets are 16, 32, 64, 128, 256, 512, 1,024 and 2,048 trajectories
**per seat per pair**. At least 256/seat is required before a pair can leave
the top-up rotation on precision. The desired CI half-widths are 0.5 percentage
points for balanced wins and 0.75 points for each seat. These are goals, not
guaranteed widths. At 2,048/seat the queue stops rather than spending without
bound; any unresolved comparisons remain explicitly uncertain. Repeated
inspection/precision stopping means displayed normal intervals are nominal,
not simultaneous or anytime-valid guarantees. The old attacker queue does not
automatically restart while matrix scoring is active.

For a policy A against B, let x be A's win rate as P1 and y its win rate as P2.
The balanced cell is (x+y)/2. Independent seat variances add, then divide by
four. In the seat matrix, [A,B]=x and [B,A]=1-y. **The seat matrix is not an
antisymmetric copy of the balanced matrix.**

## Validation and execution log

### Overnight extension and failure review — 26 November 06:49 UTC

The current GPU worker remains uninterrupted. A separate lightweight supervisor
waits for its complete 128/seat panels, then runs the authorized G0 top-ups
through 256/seat. It reuses every saved opening and completed game. Ordinary
D1 gets the existing exact-opening precision replay at 192 and 256 as well.
Expected added time is roughly **3–5 hours**; combined remaining campaign is
roughly **8–13 hours**, depending on how often G0 requires later solves. These
are throughput estimates, not deadlines or automatic stop times.

The existing runner previously had no automatic recovery. The new supervisor
allows two retries per phase for recognized CUDA/resource failures or an
unexpected process exit. It never retries strategy/identity assertions blindly,
never resumes the retired queue, and starts a replacement only after the prior
worker exits. The same process lock prevents concurrent GPU scorers. Every
completed game is atomic and reused; an unfinished trajectory may be repeated.
The dashboard exposes the extended schedule and supervisor failure state.

Checks: all four Linux scheduling/recovery tests passed, including handoff,
retry limits, incomplete records and refusal to retry assertions. Frozen policy
and code manifests passed unchanged; the earlier full-size G0 checks passed
both seats. The extension changes sample allocation and summaries only.

At 06:49, the only CUDA worker used about **4.9 GiB VRAM** and **27 GiB host
RAM**. Disk had **6.109 GiB free**; current match records occupied only **5.7
MiB**, and event/worker logs were each below **2 MiB**. This extension writes
small records/logs and does not build another opening or A011 cache. There is
no observed resource blocker. An unseen numerical failure, credit exhaustion
or host interruption remains possible; the supervisor survives SSH disconnects
but cannot survive/recover a VM reboot by itself. No files were deleted.

Implementation: `scripts/topup_pbs_frozen_matrix.py`; validation and supervisor
receipts are stored beside the frozen-matrix results. The original fingerprinted
focus wrapper and all playing/scoring algorithms remain unchanged.

### Focused allocation and G0 — 26 November

The user requested earlier precision on informative matchups, retirement of C2,
then the G0 endpoint. The engineering and compact-matrix projects remain for a
later discussion.

| Continued pair | Question | Current refinement endpoint |
|---|---|---|
| G100 / G50 | Does weakening the gadget help against an otherwise identical policy? | 128/seat |
| C4 / G100 | Does the larger refitted policy beat the simpler C4 recipe? | 128/seat |
| C4 / G50 | Does regularization change that comparison? | 128/seat |
| G100 / A011 | Confirm the promising result against neural search | 128/seat |
| G50 / A011 | Check whether the apparent G100/G50 ranking depends on opponent | 128/seat |
| C4 / H152 | Tighten the hybrid comparison whose interval still includes 50% | 128/seat |

No more C2 games, C4/A011, G100/H152 or G50/H152 games are scheduled. The last
two already show an advantage over H152 in the current nominal intervals;
their marginal precision is less valuable than the direct leader comparisons.
This is a compute-allocation decision, not proof of a universal policy ranking.
At the 05:42 review, C4 won 50.940% [50.112%, 51.768%] against C2 at 32/seat.

At 05:46 the old queue was stopped with **922 completed trajectories**. A
takeover receipt records their aggregate SHA-256. The replacement verifies that
digest before releasing the old process. It preserves the original manifest,
policy identities, per-pair seed IDs and every scored game. Unfinished games
may replay; no completed game is overwritten. The existing A011 opening pool
contains samples through index 127 for all four original candidates. The
replacement uses the same cache key and seed-to-block mapping, but only scores
the selected two candidates. It refuses to rebuild this opening unexpectedly.

After all six pairs reach 128/seat, **G0** is evaluated against C4, G100, G50 and
H152 in both seats, plus three own-attacker panels: ordinary D1, minimum-raise
once then D1, and minimum-raise twice then D1. These attackers query G0 itself,
not G100/G50. Both seats are scored. Cover all panels at 16/seat, then 32, 64 and
128. **06:49 update: the user authorized further G0 top-ups at 192 and 256
per seat for all four matchups and all three attacker panels.** The six
non-G0 focused comparisons retain their 128/seat endpoint. This finite study
does not resume any older evaluation or training queue.

G0 changes only the later handoff: alpha=0 in the existing regularized gadget.
The inferred opponent reference is taken from the previous played average,
before the final opponent reply. Actual opponent ranges/hands are not revealed.
The opponent still optimizes its actions within that subgame; removing EXIT
does not make it a fixed opponent. This endpoint forfeits the original gadget's
safety interpretation. Opening, M, edge budgets, update counts and block
commitment all match G100/G50.

Head-to-head scoring keeps the original 1,024-rollout controls. G0 attacker
scoring uses the established 256-rollout controls and integrated private hands;
at each checkpoint ordinary D1 also gets the validated exact-opening / CALL
residual estimate. N=1/2 retain the established estimator. Publish fixed-size
complete prefixes, rather than the subset of quick games. Sampling intervals
do not establish true exploitability, and selection from preliminary results
does not make the nominal intervals simultaneous guarantees.

Implementation: `scripts/focus_pbs_frozen_matrix.py`. G0 results and its frozen
manifest live in `gadget_zero_20261126`; the existing matrix directory keeps
all new head-to-head scores. G0 links to the existing opening/M, so no large
opening copy, rebuild or additional A011 cache is needed. At takeover the VM
had about 6.1 GiB free; this schedule writes small score/log files, not another
multi-GiB policy export. No artifacts were deleted.

Validation completed at 05:52 UTC: 26 CPU/GPU checks passed, including fused and
CUDA-graph parity at alpha=0, 0.5 and 1. Full-size G0 handoff checks passed in
both seats (31.2 and 27.8 seconds including export/checks). Existing A011 cached
opening SHA-256 was verified. Worker 351161 launched and was observed advancing
G100/G50 toward 64/seat at 05:53. Dashboard desktop/mobile checks passed with no
JavaScript errors. The 32/seat A011 results now put G100 at 51.028%
[50.175%, 51.882%] and G50 at 51.173% [50.240%, 52.106%]: the earlier opposite
point-estimate ordering did not persist, reinforcing the need for more data.

### 03:58 UTC: production memory failure and recovery

At 02:25 the first full A011 opening exhausted GPU memory. Two earlier paused
attacker scorers still held 4.2 GiB; the active scorer had grown to 27.06 GiB.
The short four-update validation had not reproduced this production memory
peak. That was an insufficient resource gate, not evidence of a policy failure.

All ten non-A011 pairings had already finished 16 games per seat: **320 saved
games**, with no A011 games yet scored. Recovery verified their record digest
and all prior attacker records unchanged. It released only the two obsolete
paused scorer processes; their saved policies/scores remain, while any
unfinished old game may need replay on a later explicit resume. No artifacts
were deleted. Their owners remain paused and must not be resumed blindly.

The new resource wrapper leaves the frozen policy/solver/estimator manifest
unchanged. It preloads candidate models and opening arrays before entering
A011's precision context (also preventing a resume-only lazy-load side effect),
clears unused allocator reservations, uses expandable allocator segments, and
checks for at least 29 GiB effective GPU capacity before the opening. The real
preflight measured 29.70 GiB free and 30.78 GiB effective capacity. Worker349479
resumed directly at A011, skipping all completed games. Full-budget progression
is verified past the original failure point: 128/4,096 updates at 03:59:46,
about 0.47 seconds/update, GPU use about 98% and 25.4 GiB resident memory.
The shared opening pass is expected to take roughly 32 minutes at that rate,
before later-play scoring. This is active production work, not another smoke
test; its requested private-iterate extracts will serve all four opponents and
subsequent precision top-ups. No completed A011 score is claimed yet.

### 01:40 UTC: reuse and apparent-stall audit

The scorer is healthy. C2/H152 and C4/H152 each completed 16 trajectories per
seat, and G100/H152 is loading its saved opening. Audit of the event log found
24 later-solve starts and **zero repeated policy/history solves**. Each of the
nine completed array loads occurred once; no candidate opening was rebuilt.

C4's first 32-game batch took 552.8 seconds, of which 437.1 seconds (79%)
were loading/decompressing/checking its four saved arrays. Only 1.28 seconds
were spent on rollout controls. This is a startup cost: the persistent process
retains these CPU arrays across opponents and sample top-ups. G50 and G100 share
one opening object, so G50 does not repeat G100's array loading. A long unchanged
`loading_policy_array` event means the synchronous load is still running, not
that the opening CFR solve has restarted.

Persistence has different scopes:

- Candidate openings and each completed game's record are durable on disk.
  Resuming skips completed games and checks the frozen policy/code manifest.
- A011's requested private-iterate opening blocks are saved in compressed
  cohort caches when its phase is reached. Fresh cohorts still require fresh
  private draws; existing cohort extraction is reused for later precision levels.
- Deterministic later candidate solves currently use a 32-block memory LRU
  **per policy and seat**. They are not all durable. Eviction or a worker restart
  can require rebuilding a later block, although no such repeated solve was
  observed in this audit. The running worker was left intact to preserve its
  loaded arrays and caches.

- 01:00 UTC: G50 queue owner and scorer paused in memory. It had completed the
  64-game checkpoint and begun loading the next scoring pass. All saved games,
  openings and precision outputs remain intact. No experiment artifacts deleted.
- Finite GPU checks compare real C2/H152 matches with the existing scalar
  evaluator, compare one-pass A011 extraction with the archived two-pass path,
  run whole private-block games, and verify that adding controls changes neither
  actions nor raw scores. Production requires the checks to pass.
- 01:13 UTC: all GPU checks passed. C2/H152 complete-game score discrepancies
  were zero and 1.1e-16 in the two seats. All 297 inspected A011 probability/
  belief rows agreed with the archived extraction within tolerance. Four
  private-block games and four control-invariance games completed. The controls
  generated 1.09 million cheap baseline rollouts in 0.193 seconds in this small
  test; this is not the throughput of complete search-policy matches. Peak GPU
  allocation was 24.10 GiB. A final report-writing exception (duplicate UTC key)
  occurred after the successful receipt was saved; it was fixed without
  repeating or changing the successful checks.
- 01:20 UTC: both seat-conversion and linear-iterate-sampling unit tests passed
  locally and on the VM. Persistent worker347175 launched; policy identities and
  evaluator source hashes frozen in the manifest. It begins with the four H152
  pairs, then the six candidate pairs, then a shared A011 opening pass. Each
  precision level covers all pairs before increasing its sample count.
- The live dashboard passed browser checks for both matrix dimensions, the
  historical seat scores and their correct transposition, and horizontal
  scrolling on a narrow viewport. No browser script errors. The compact local
  mirror is updating both matrices without transferring large policy files.
- Artifacts: `artifacts/pbs_sog_learning_lab_20261121/frozen_matrix_20261126`.
  Frozen definitions/hashes are in `manifest.json`; per-game records under
  `matches/<left>__<right>/records/`; opening cache under `a011_opening_cache/`;
  live results/status, logs and validation reports are separate small files.

## Preliminary interpretation — 26 November 04:15 UTC

All ten new completed pairs currently have only 16 trajectories per seat.
These are exploratory nominal intervals across multiple comparisons, not a
settled ranking. Candidate/A011 matches have not yet been scored.

- **C4 and G50 show the clearest initial advantage over H152:** balanced
  51.635% [50.310,52.961] and 51.885% [50.724,53.046], respectively.
  C2 is 50.533% [49.252,51.815]; G100 is 50.137% [49.072,51.203].
- **G50 is the most interesting isolated intervention.** It shares G100's
  opening/M and changes only later handoffs. Its P2 win rate against H152 is
  52.593% [50.593,54.593], versus G100's 49.651% [48.140,51.163]. Direct balanced
  G50/G100 also points the same way, 50.691% [49.422,51.960], but remains
  unresolved. This supports investigating handoff regularization, not claiming
  that it reduces exploitability.
- **Extra opening edges remain promising:** C4 scores 50.936%
  [49.538,52.334] directly against C2 and also has the higher H152 score.
  Both comparisons need more precision to establish that difference.
- **No clear gain from the G100 package yet.** It does not convincingly beat
  C2 or C4. This comparison changes M, opening construction and later compute;
  it cannot isolate the effect of refitting M.
- **None of the six balanced candidate/candidate intervals excludes 50%.**
  C4/G50 is essentially tied at the current point estimate. Head-to-head
  success against H152 is useful evidence about these matchups, not a Nash-gap
  estimate or proof that either candidate surpasses A011.

The recovered A011 shared opening is progressing normally: 2,048/4,096 updates
at 04:14:41. The queue remains unchanged and will fill those comparisons before
returning to precision top-ups.

## Overnight findings — 26 November 14:23 UTC

[Frozen analysis data](../../data/pbs_frozen_overnight_review_20261126.json).
This section records the review; the live matrices below continue updating.

### Execution

All six focused comparisons reached **128 trajectories per seat at 08:19**.
All G0 panels reached 128/seat at **12:51**, and the supervisor automatically
started the top-ups. There were **no failures or retries after the 06:49 launch**.
At review, all four G0 matchups had finished 192/seat; attacker panels had about
150/seat saved and reported their complete 128/seat checkpoint. Both continue
toward 256/seat. GPU utilization was 100%, with about 4.7 GiB VRAM used and
6.09 GiB disk free. No training or new opening construction ran.

The immutable scorer's old publication milestones omitted 192. A read-only
dashboard adapter now publishes this predeclared completed prefix, verified
against all existing published means and CI widths to within 1e-10. Sampling,
policies, saved games and the GPU worker are unchanged. The matrix plot also
receives these corrected scores.

### Head-to-head results

Balanced wins average the two seats equally. These are nominal 95% intervals,
without adjustment for multiple comparisons.

| G0 opponent | Per seat | G0 balanced win [95% CI] | G0 as P1 | G0 as P2 |
|---|---:|---:|---:|---:|
| C4 | 192 | **50.869% [50.477, 51.261]** | 50.913% | 50.825% |
| G100 | 192 | 50.167% [49.818, 50.517] | 49.845% | 50.489% |
| G50 | 192 | 50.165% [49.754, 50.576] | 50.712% | 49.618% |
| H152 | 192 | **51.719% [51.360, 52.077]** | 51.550% | 51.887% |

G0 beats H152 in both seats, with individual intervals [51.038,52.063] and
[51.386,52.389]. It also beats C4 in this panel. G0/G50 and G0/G100 remain
unresolved. There is no direct G0/A011 score; a common opponent cannot establish
that ordering.

Other focused comparisons at 128/seat:

| Row policy / opponent | Balanced win [95% CI] |
|---|---:|
| C4 / H152 | 50.736% [50.206, 51.265] |
| G100 / A011 | 50.493% [50.016, 50.971] |
| G50 / A011 | 50.819% [50.333, 51.305] |
| G50 / G100 | 50.434% [50.030, 50.837] |
| G100 / C4 | 50.341% [49.894, 50.789] |
| G50 / C4 | 50.290% [49.840, 50.740] |

G50 has a small direct edge over G100, though its interval only narrowly excludes
50%; treat it as suggestive after multiple comparisons. Its advantage over
A011 is more resolved. Neither G50 nor G100 has established a direct advantage
over C4 here.

### Own attackers reveal a different picture

G0 at 128/seat; ordinary D1 uses exact opening integration plus the validated
tail residual estimator. N=1/2 use the existing action controls. Gap means
100% minus both defender seat win rates, an attacker-specific diagnostic.

| Attacker | G0 P1 win [95% CI] | G0 P2 win [95% CI] | Gap, pp [95% CI] |
|---|---:|---:|---:|
| Ordinary D1, exact opening | 49.834% [49.081, 50.587] | 50.454% [50.163, 50.745] | -0.288 [-1.095, 0.519] |
| Minimum-raise once, then own D1 | 48.970% [47.830, 50.110] | 49.372% [48.286, 50.458] | 1.658 [0.083, 3.232] |
| Minimum-raise twice, then own D1 | 49.477% [47.237, 51.718] | **46.455% [44.923, 47.987]** | **4.068 [1.354, 6.781]** |

Negative ordinary-D1 gap is not negative true exploitability: the attacker is
limited, and there is sampling uncertainty. The P2 exact-opening estimate has
only nine tail samples, so its normal interval should not be overinterpreted.

A read-only audit paired the first 128 G0/G100 games by their verified common
random seed, using differences of controlled scores. Each policy faces its
own recomputed attacker, not a common frozen opponent. Against N=2, **G0's gap
is 3.198 pp worse than G100's [0.742,5.654]**. Most degradation is P1:
**-2.840 pp [-4.478,-1.201]**. Its P2 change is -0.358 pp [-2.188,1.472],
unresolved. Thus P2 is G0's weakest absolute N=2 score, but P1 explains most
of its measured degradation from G100. This is an exploratory nominal interval.
The N=1 G0/G100 difference is unresolved. G0/G50 has only 64 matched games
per seat, and its N=1/2 differences remain unresolved too.

The fractions of sampled defender paths actually leaving the saved opening:

| Attacker prefix | G0 P1 beyond opening | G0 P2 beyond opening |
|---|---:|---:|
| N=0 | 18.75% | 3.125% |
| N=1 | 59.375% | 24.219% |
| N=2 | 76.563% | 57.813% |

These are sampled played-path fractions, distinct from exact-integrator tail
mass, which also covers hypothetical defender replies queried by D1.

### Interpretation and next decision

G0/G50/G100 share exactly the same opening, M and later compute budgets: their
differences isolate the handoff rule. Removing the gadget is not a uniform
improvement. It can help against fixed opponents while leaving later play more
vulnerable to an attacker that steers away from ordinary-D1 paths. This is
consistent with a trade-off between trusting the inherited reference range
and retaining the gadget's protection; scores alone do not identify which
ranges or leaf values cause the problem.

Finish the already-running 256/seat top-ups, especially N=2. Do not choose G0
solely from its hybrid score or ordinary-D1 gap. G50 remains an interesting
compromise, but its attacker sample is too small to call it the best robust
policy. The next useful diagnostic would inspect the later P1 subgames where
G0/G100 disagree under N=2: compare inherited ranges, gadget entry and CALL/M
decisions on the same positions. No new experiment was launched in this review.

<!-- LIVE_FROZEN_MATRICES -->

## Live matrices

Updated 2026-11-29T23:20:30Z. Stage: **engineering_checks**.

Cells show win % [nominal 95% CI]. `h` marks the archived A011/H152 confirmation pool. Pending cells have no completed fixed-size sample block. Self-play is not scheduled.

### 1. Balanced win rates

Row policy win rate, averaged equally across its P1 and P2 seats. Reverse cells are complements.

**Current allocation:** 2x2_50: indefinite head-to-head top-ups against G0, G50. Eight-game cohorts in both seats; cumulative targets increase by64 with no final cap. Other matchups and attackers are paused; their saved results remain visible.

| Row / column | C2 | C4 | G100 | G50 | G0 | 2x2_50 | A011 | H152 |
|---|---|---|---|---|---|---|---|---|
| C2 | — | 49.060% [48.232, 49.888] | 49.865% [49.086, 50.644] | 49.108% [48.207, 50.008] | pending | pending | 49.531% [48.489, 50.573] | 50.635% [49.787, 51.483] |
| C4 | 50.940% [50.112, 51.768] | — | 49.659% [49.211, 50.106] | 49.710% [49.260, 50.160] | 49.131% [48.739, 49.523] | pending | 50.097% [49.186, 51.009] | 50.736% [50.206, 51.265] |
| G100 | 50.135% [49.356, 50.914] | 50.341% [49.894, 50.789] | — | 49.566% [49.163, 49.970] | 49.833% [49.483, 50.182] | 49.606% [49.317, 49.895] | 50.493% [50.016, 50.971] | 51.008% [50.168, 51.849] |
| G50 | 50.892% [49.992, 51.793] | 50.290% [49.840, 50.740] | 50.434% [50.030, 50.837] | — | 49.835% [49.424, 50.246] | 49.943% [49.863, 50.024] | 50.819% [50.333, 51.305] | 51.460% [50.760, 52.161] |
| G0 | pending | 50.869% [50.477, 51.261] | 50.167% [49.818, 50.517] | 50.165% [49.754, 50.576] | — | 50.006% [49.923, 50.088] | pending | 51.719% [51.360, 52.077] |
| 2x2_50 | pending | pending | 50.394% [50.105, 50.683] | 50.057% [49.976, 50.137] | 49.994% [49.912, 50.077] | — | 50.856% [50.471, 51.242] | 51.096% [50.755, 51.436] |
| A011 | 50.469% [49.427, 51.511] | 49.903% [48.991, 50.814] | 49.507% [49.029, 49.984] | 49.181% [48.695, 49.667] | pending | 49.144% [48.758, 49.529] | — | 50.701% [50.473, 50.930] h |
| H152 | 49.365% [48.517, 50.213] | 49.264% [48.735, 49.794] | 48.992% [48.151, 49.832] | 48.540% [47.839, 49.240] | 48.281% [47.923, 48.640] | 48.904% [48.564, 49.245] | 49.299% [49.070, 49.527] h | — |

### 2. Row as P1 versus column as P2

**Every cell is P1 win %.** Transposing swaps the two policies' seats; it does not simply complement the original cell.

| Row / column | C2 | C4 | G100 | G50 | G0 | 2x2_50 | A011 | H152 |
|---|---|---|---|---|---|---|---|---|
| C2 | — | 49.329% [47.889, 50.770] | 49.450% [48.274, 50.625] | 49.506% [48.307, 50.705] | pending | pending | 51.148% [50.161, 52.135] | 51.794% [50.710, 52.879] |
| C4 | 51.209% [50.392, 52.026] | — | 49.597% [48.873, 50.322] | 50.150% [49.471, 50.830] | 49.175% [48.586, 49.764] | pending | 50.879% [49.754, 52.005] | 50.899% [50.035, 51.763] |
| G100 | 49.720% [48.699, 50.741] | 50.280% [49.755, 50.806] | — | 49.782% [49.254, 50.310] | 49.511% [48.980, 50.041] | 49.837% [49.488, 50.187] | 51.158% [50.542, 51.774] | 51.182% [49.996, 52.368] |
| G50 | 51.291% [49.947, 52.635] | 50.731% [50.141, 51.321] | 50.650% [50.039, 51.260] | — | 50.382% [49.975, 50.790] | 50.042% [49.927, 50.158] | 51.622% [51.005, 52.238] | 51.195% [50.397, 51.994] |
| G0 | pending | 50.913% [50.396, 51.431] | 49.845% [49.390, 50.300] | 50.712% [49.999, 51.426] | — | 50.105% [49.990, 50.219] | pending | 51.550% [51.038, 52.063] |
| 2x2_50 | pending | pending | 50.625% [50.166, 51.085] | 50.155% [50.044, 50.267] | 50.093% [49.975, 50.212] | — | 51.543% [50.984, 52.101] | 51.392% [50.926, 51.858] |
| A011 | 52.086% [50.251, 53.921] | 50.685% [49.250, 52.120] | 50.172% [49.442, 50.901] | 49.983% [49.231, 50.735] | pending | 49.830% [49.299, 50.362] | — | 51.936% [51.565, 52.307] h |
| H152 | 50.524% [49.220, 51.828] | 49.428% [48.817, 50.038] | 49.166% [47.975, 50.357] | 48.275% [47.123, 49.426] | 48.113% [47.611, 48.614] | 49.201% [48.705, 49.697] | 50.533% [50.266, 50.800] h | — |

### Sample counts and precision

| Pair | Completed P1/P2 games for first policy | Scored per seat | Balanced CI half-width, pp | Allocation |
|---|---:|---:|---:|---|
| C2 / H152 | 49 / 41 | 32 | 0.848 | retained; no more games |
| C4 / H152 | 128 / 128 | 128 | 0.529 | retained; no more games |
| G100 / H152 | 32 / 32 | 32 | 0.841 | retained; no more games |
| G50 / H152 | 32 / 32 | 32 | 0.701 | retained; no more games |
| C2 / C4 | 32 / 32 | 32 | 0.828 | retained; no more games |
| C2 / G100 | 32 / 32 | 32 | 0.779 | retained; no more games |
| C2 / G50 | 32 / 32 | 32 | 0.901 | retained; no more games |
| C4 / G100 | 128 / 128 | 128 | 0.448 | retained; no more games |
| C4 / G50 | 128 / 128 | 128 | 0.450 | retained; no more games |
| G100 / G50 | 128 / 128 | 128 | 0.403 | retained; no more games |
| C2 / A011 | 32 / 32 | 32 | 1.042 | retained; no more games |
| C4 / A011 | 32 / 32 | 32 | 0.912 | retained; no more games |
| G100 / A011 | 128 / 128 | 128 | 0.477 | retained; no more games |
| G50 / A011 | 128 / 128 | 128 | 0.486 | retained; no more games |
| G0 / C4 | 236 / 235 | 192 | 0.392 | retained; no more games |
| G0 / G100 | 192 / 192 | 192 | 0.349 | retained; no more games |
| G0 / G50 | 192 / 192 | 192 | 0.411 | retained; no more games |
| G0 / H152 | 192 / 192 | 192 | 0.359 | retained; no more games |
| A011 / H152 | 384 / 384 | 384 | 0.229 | archived |
| 2x2_50 / G50 | 3535 / 3533 | 3528 | 0.080 | final candidate queue |
| 2x2_50 / H152 | 264 / 264 | 264 | 0.340 | final candidate queue |
| 2x2_50 / G100 | 264 / 264 | 264 | 0.289 | final candidate queue |
| 2x2_50 / G0 | 3534 / 3534 | 3528 | 0.082 | final candidate queue |
| 2x2_50 / A011 | 256 / 256 | 256 | 0.385 | final candidate queue |

### G0 against its own attackers

N is the number of attacker turns forced to minimum-raise before using fresh D1 against G0. Gap = 100% minus the two defender seat win rates; this is an attacker-specific diagnostic.

| N | Scored / seat | G0 P1 win [95% CI] | G0 P2 win [95% CI] | Gap, pp [95% CI] |
|---|---:|---:|---:|---:|
| 0 | 192 | 49.979% [48.974, 50.985] | 50.738% [49.974, 51.502] | -0.717 [-1.980, 0.545] |
| 1 | 192 | 48.956% [47.973, 49.938] | 49.714% [48.891, 50.537] | 1.330 [0.049, 2.612] |
| 2 | 256 | 50.465% [49.000, 51.931] | 46.500% [45.398, 47.602] | 3.035 [1.201, 4.869] |

Ordinary D1 with the previously validated exact-opening estimator: P1 49.700% [49.073, 50.327]; P2 50.473% [50.300, 50.645]. Gap -0.17234099078892484 pp; 95% CI [-0.8226169483550124, 0.47793496677716274].
