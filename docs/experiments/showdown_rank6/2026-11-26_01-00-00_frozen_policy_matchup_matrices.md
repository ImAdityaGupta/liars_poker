# 5v5 frozen-policy matchup matrices

## Purpose and scope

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

<!-- LIVE_FROZEN_MATRICES -->

## Live matrices

Updated 2026-11-26T05:12:41Z. Stage: **later_search**.

Cells show win % [nominal 95% CI]. `h` marks the archived A011/H152 confirmation pool. Pending cells have no completed fixed-size sample block. Self-play is not scheduled.

### 1. Balanced win rates

Row policy win rate, averaged equally across its P1 and P2 seats. Reverse cells are complements.

| Row / column | C2 | C4 | G100 | G50 | A011 | H152 |
|---|---|---|---|---|---|---|
| C2 | — | 49.060% [48.232, 49.888] | 49.865% [49.086, 50.644] | 49.373% [48.102, 50.644] | 50.237% [48.862, 51.612] | 50.635% [49.787, 51.483] |
| C4 | 50.940% [50.112, 51.768] | — | 50.442% [49.099, 51.784] | 49.984% [48.426, 51.542] | 50.348% [49.074, 51.623] | 50.840% [49.770, 51.909] |
| G100 | 50.135% [49.356, 50.914] | 49.558% [48.216, 50.901] | — | 49.309% [48.040, 50.578] | 51.506% [50.405, 52.608] | 51.008% [50.168, 51.849] |
| G50 | 50.627% [49.356, 51.898] | 50.016% [48.458, 51.574] | 50.691% [49.422, 51.960] | — | 50.841% [49.443, 52.239] | 51.460% [50.760, 52.161] |
| A011 | 49.763% [48.388, 51.138] | 49.652% [48.377, 50.926] | 48.494% [47.392, 49.595] | 49.159% [47.761, 50.557] | — | 50.701% [50.473, 50.930] h |
| H152 | 49.365% [48.517, 50.213] | 49.160% [48.091, 50.230] | 48.992% [48.151, 49.832] | 48.540% [47.839, 49.240] | 49.299% [49.070, 49.527] h | — |

### 2. Row as P1 versus column as P2

**Every cell is P1 win %.** Transposing swaps the two policies' seats; it does not simply complement the original cell.

| Row / column | C2 | C4 | G100 | G50 | A011 | H152 |
|---|---|---|---|---|---|---|
| C2 | — | 49.329% [47.889, 50.770] | 49.450% [48.274, 50.625] | 49.418% [47.926, 50.909] | 51.345% [50.112, 52.579] | 51.794% [50.710, 52.879] |
| C4 | 51.209% [50.392, 52.026] | — | 49.885% [47.481, 52.289] | 50.747% [47.972, 53.522] | 50.803% [49.324, 52.283] | 51.003% [49.151, 52.854] |
| G100 | 49.720% [48.699, 50.741] | 49.002% [47.808, 50.197] | — | 48.904% [47.332, 50.475] | 52.442% [51.165, 53.718] | 51.182% [49.996, 52.368] |
| G50 | 50.672% [48.613, 52.731] | 50.779% [49.362, 52.195] | 50.286% [48.292, 52.279] | — | 52.485% [50.634, 54.335] | 51.195% [50.397, 51.994] |
| A011 | 50.871% [48.414, 53.328] | 50.107% [48.031, 52.183] | 49.429% [47.633, 51.224] | 50.802% [48.706, 52.898] | — | 51.936% [51.565, 52.307] h |
| H152 | 50.524% [49.220, 51.828] | 49.323% [48.252, 50.395] | 49.166% [47.975, 50.357] | 48.275% [47.123, 49.426] | 50.533% [50.266, 50.800] h | — |

### Sample counts and precision

| Pair | Completed P1/P2 games for first policy | Scored per seat | Balanced CI half-width, pp | Precision target reached |
|---|---:|---:|---:|---|
| C2 / H152 | 32 / 32 | 32 | 0.848 | no |
| C4 / H152 | 32 / 32 | 32 | 1.070 | no |
| G100 / H152 | 32 / 32 | 32 | 0.841 | no |
| G50 / H152 | 32 / 32 | 32 | 0.701 | no |
| C2 / C4 | 32 / 32 | 32 | 0.828 | no |
| C2 / G100 | 32 / 32 | 32 | 0.779 | no |
| C2 / G50 | 30 / 30 | 16 | 1.271 | no |
| C4 / G100 | 16 / 16 | 16 | 1.342 | no |
| C4 / G50 | 16 / 16 | 16 | 1.558 | no |
| G100 / G50 | 16 / 16 | 16 | 1.269 | no |
| C2 / A011 | 16 / 16 | 16 | 1.375 | no |
| C4 / A011 | 16 / 16 | 16 | 1.275 | no |
| G100 / A011 | 16 / 16 | 16 | 1.101 | no |
| G50 / A011 | 16 / 16 | 16 | 1.398 | no |
| A011 / H152 | 384 / 384 | 384 | 0.229 | archived |
