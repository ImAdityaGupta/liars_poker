# Final continuation candidate: larger opening and G50 handoffs

**27 November 2026. Status: final 3.12M-edge / 8,192-update policy built; initial attacker scores complete; fixed matches resumed at15:44UTC after repairing out-of-order reporting.**

Dashboard: <http://localhost:18113/games>. VM61054688, one RTX5090. This extends the [whole-policy continuation-game study](2026-11-26_23-00-00_whole_policy_continuation_games.md), then builds and evaluates one combined candidate. It does not resume older research queues.

**Policy label: `2x2_50`.** This names the final richer continuation-game candidate with G50 handoffs. Completed fixed-match cohorts appear in the [consolidated policy matrix](2026-11-26_06-00-00_all_frozen_policy_matrix.md) and the [seat-specific matrix](2026-11-26_01-00-00_frozen_policy_matchup_matrices.md). Internal artifact names remain unchanged.

## Question and decision

Can the better continuation architecture from the expanded data comparison improve our strongest large-opening recipe? The initial 128-PBS comparison favored the 2-by-2 continuation game in prediction error, but did **not** establish a playing-strength advantage. Its ordinary-D1 gap was 0.447pp versus 1.228pp for single M, with overlapping sampling intervals. Architecture selection remains an experimental choice, not proof of a winner.

The continuation game gives the actor CALL/A/B and the opponent private X/Y responses, using four fixed payoff matrices per claim. Both sides adapt their latent choices to the PBS during CFR+. The single-M alternative remains CALL versus one fixed continuation matrix. Both fitted banks are preserved.

## Queue, in order

1. Resume the existing 512-training-PBS-per-claim collection. Reuse completed labels. Finish both 32k-update fits and their 8,192-update uniform-four-ply openings.
2. Complete N0 and N2 scoring at 64 trajectories per seat, plus exact-opening precision for N0. If the paired architecture comparison is unresolved, top up only these expanded-data policies to 128 per seat. The old blanket 128/256-PBS-policy top-ups are removed.
3. Freeze the selected architecture, fitted-bank checksum and complete final recipe. Build the large opening once.
4. Evaluate the final candidate progressively at 16, 64, 128 and 256 trajectories **per seat per panel**: N0, N1, N2, G50 and H152. Save every completed trajectory. Refresh cached exact-opening N0 scoring after each level. Fixed matches batch and deduplicate policy queries.
5. Write the final machine-readable and Markdown report; stop when this finite queue is complete.

N0 is the policy's actual D1 attacker. N1/N2 force the attacker's first one/two decisions to minimum raise, then use that D1. These are diagnostic attackers, not exact exploitability. H152 is the frozen hybrid reference; G50 is the historical refitted-M large policy with its 50/50 later gadget. The final candidate gets an independent seed stream from architecture selection.

### Registered architecture rule

Use matched, ordinary control-variate scores for paired differences; report exact-opening estimates separately. Combine both seats and N0/N2, retaining paired covariance across panels by forming one difference per seed index. If either family shows a clearly supported regression exceeding 1pp in balanced win rate, use single M. Otherwise choose the architecture supported by the pooled paired interval. If still unresolved after the bounded top-up, prefer the continuation game only if its validation error is lower and its balanced point estimate is no worse than -0.5pp. Mark that decision **provisional**. Otherwise retain single M.

This rule avoids spending the entire night trying to distinguish two nearly tied preliminary policies. Subsequent independent final-policy evaluation is still necessary.

## Frozen final recipe

| Component | Setting |
|---|---|
| Opening | Uniform four plies, then 2,097,152 additional edges; approximately 3.12M total |
| Opening growth | 16 stages, 16 selection updates each |
| Allocation | 50% ordinary reach, 25% P1 unilateral-BR reach, 25% P2 unilateral-BR reach |
| Final opening solve | 8,192 alternating CFR+ updates |
| Later local trees | Depth two, 65,536 additional edges, four growth stages of 16 selection updates |
| Later solve | 1,024 updates; terminal cutoff10, maximum depth8 |
| Handoff | G50: alpha0.5 mixture of gadget-entered and reference opponent ranges |
| Execution | Commit to the solved frontier; do not re-solve inside the committed block |
| Growth state | Retain compatible real-action regrets, restart averaging |
| Numeric storage | Float32 solver state and averages; lossless compressed exports |

The 50/25/25 allocation rule and the **50/50 gadget** are separate mechanisms. The opening has no inherited gadget; G50 changes subsequent handoffs. The matrices stay fixed during this final build and evaluation.

## Engineering findings and fixes

### Full-size richer leaves need different memory placement

The old fully resident 2-by-2 engine does not fit the 3.12M-edge tree on a 32GB5090. The new engine keeps all regrets, actual-action averages and arithmetic on the GPU, but stores the latent leaf-action **average accumulators** in pinned host memory. CUDA graphs stream bounded chunks to and from those accumulators. No probabilities, hands, arithmetic precision or updates are dropped.

Both-seat small-tree comparisons against the original resident implementation agree exactly in the tested policies, values and best-response values. Full-size measurements on the saved 3,121,385-edge topology:

| Leaf workspace | Time/update | Peak allocated GPU memory |
|---|---:|---:|
|16,384 rows|1.349s|29.591GiB|
|65,536 rows|1.354s|30.298GiB|

Choose16,384 for the richer opening. This means about **3.1 hours for 8,192 updates**, before growth/checkpoint/export time. This is materially slower than the single-M opening and must not be described using the old single-M timing. Later 64k-edge solves remain fully resident; smoke timings were roughly18-20s for an early uncovered history at1,024 updates. These are timings, not policy-quality results.

The full-size richer opening successfully exported and reloaded bit-for-bit. Its 32-update validation export occupied3.02GiB and export/validation took77.6s. Compression at convergence may differ.

### Exact restart state

Reconstructing the current strategy by renormalizing saved regrets introduced tiny changes at restart. Near-tied latent actions amplified them. The final builder now saves and restores **the exact current policy rows**, in addition to regrets, sums, latent choices, gadget state and update counters. Restart equivalence and growth transfer are checked separately.

Checkpoint writes are atomic and compressed. They reserve8GiB for the final export. If a new rolling checkpoint cannot coexist with its predecessor within that budget, the new temporary file is discarded and the previous valid checkpoint retained; solving can continue. The newly created construction checkpoint is removed only after verified final export. Historical policies are untouched.

### Scope of validation

Gates cover both actor orientations, G50 alpha1 equivalence and alpha0.5 ranges, full-size memory/speed, both-player latent best-response selection, growth transfer, exact resume, full-size export/reload, genuine later queries and N0/N1/N2/H152 games, and the final build/score/resume/precision entry points. Small floating-point tolerances are allowed where appropriate. Production launch checks a manifest of the released code hashes.

## Storage and provenance

The user approved removing four obsolete groups: old32-update large-tree smoke checkpoint/policy, original-M resumable checkpoint, A011 reconstruction caches, and the earlier continuation smoke opening. Removed20.285GiB nominal; all historical final playable policies, scores, logs, fitted banks and current labels remain. Receipt: `final_checks/approved_cleanup.json` under the study directory.

All new work lives under `artifacts/pbs_sog_learning_lab_20261121/continuation_games_20261126`:

- `final_checks/`: numerical/timing/integration receipts and released code hashes.
- `final/selection.json`: frozen architecture, evidence and reason, including whether provisional.
- `final/growth.json`, `opening_curve.jsonl`: allocation and opening-category changes over updates.
- `final/opening/`: one verified reusable playable opening.
- `final/n0`, `n1`, `n2`, `precision`, `matches/`: resumable game records, estimates and integration caches.
- `final/report.md`, `report.json`: final summary after the queue completes.

### Launch record

At05:21UTC, all eight release gates passed. Supervisor5589 resumed the existing collection as task12 of46; earlier completed tasks are retained. The remaining schedule includes bounded selection, final construction and all evaluation levels, with a Markdown/JSON report refreshed after each level. There were26.745GiB free at launch. No final-policy strength result exists yet.

At05:22:20UTC, supervisor5589 and collector5590 were both alive: claim35 was at384/512 teacher updates, the last96-PBS batch completed in41.2s, and the GPU reported100% utilization. There were26,846 saved labels out of39,326 requested. The collector's current-pass counter was19,582 because it has not yet revisited retained labels at later claims; the dashboard counts all saved labels.

The build entry point passed growth, export and idempotent reuse for both architectures. The actual final evaluation entry points passed12 attacker trajectories and8 fixed-match trajectories, repeat invocation without overwriting completed records, and cached exact-opening replay. These are engineering fixtures and are excluded from reported production scores. The browser check passed with no JavaScript errors, preserved zoom and a narrow-screen layout check.

The single-M3.12M-edge benchmark measured0.1716s/update and27.107GiB peak, approximately23.4min for8192updates before other work. The richer engine's approximately3.1h cost remains the appropriate estimate if that architecture is selected. Allow additional hours for the expanded comparison and progressive final scoring; evaluation time depends on how often play leaves the saved opening.

Local [engineering receipt](../../data/pbs_final_engineering_20261127.json) records the measured gates, released code hashes, disk headroom and exact46-task schedule. The queue can survive an interrupted child stage through its saved labels, fits, opening checkpoint or completed trajectories; a VM reboot still requires restarting the supervisor. No automatic rental/credit recovery is implied.

## Expanded comparison and recovery — 27 November, 11:20 UTC

All39,326 labels, both expanded fits, both uniform-four-ply policies, and128 trajectories per seat/panel completed. These are the comparison policies, **not** the final large G50 candidate.

| Model | Attacker | P1 win% [95% CI] | P2 win% [95% CI] | Gap pp [95% CI] |
|---|---|---|---|---|
| Single M | Own D1 |49.482 [48.446,50.517]|50.737 [50.604,50.870]|-0.218 [-1.262,0.826]|
|2×2 game|Own D1|50.261 [49.758,50.764]|50.522 [50.291,50.753]|-0.783 [-1.336,-0.230]|
| Single M | Minraise twice, then D1 |51.147 [49.461,52.833]|47.365 [45.429,49.300]|1.488 [-1.079,4.055]|
|2×2 game|Minraise twice, then D1|51.198 [49.451,52.945]|49.026 [47.323,50.729]|-0.224 [-2.664,2.216]|

N0 uses exact-opening integration plus suffix controls. N2 uses integrated private hands and action controls. Negative diagnostic gaps reflect limited attackers and sampling; they are not negative true exploitability. N0 P2's suffix residual has only12/9 observations for single-M/game, respectively, despite128 trajectories, so the narrow intervals deserve caution.

The registered paired **standard-estimator** aggregate favors the game by0.808pp balanced win rate, CI[-0.166,1.781]. The separate paired effects are0.760pp[-0.259,1.778] for N0 and0.856pp[-0.743,2.455] for N2. These must not be confused with differences between exact-opening estimates in the table. The data still do not establish a decisive playing-strength winner.

Validation mean claim RMSE improved0.086217→0.068158, a20.9% reduction. The rule therefore selected the2×2 game **provisionally**, with an unchanged frozen matrix checksum. Evidence: [comparison receipt](../../data/pbs_final_comparison_20261127.json).

### Why construction stopped

At08:07UTC the last growth transition failed while copying retained regrets into the fully compiled3.12M-edge engine. A65,536-edge transfer temporary needed62MiB, beyond the remaining available contiguous GPU allocation. All16 growth stages had been saved in the547MiB construction checkpoint. No final8192-update solve or final-policy evaluation had yet completed.

The earlier full-size smoke covered solving and export on a historical tree, but missed this **large-to-large regret transfer** at production memory occupancy. This was a validation gap. The repair bounds transfer temporaries to4MiB, clears unused allocator cache before transfer, and preserves the same regrets and normalization. The new recovery gate loads the actual production checkpoint, verifies every retained regret row, advances the actual final tree and exports/reloads it. It does not overwrite the saved checkpoint. Results and restart status are recorded below after that gate completes.

At11:25:29UTC the recovery gate passed on the actual3,121,387-edge tree. All2,990,313 retained regret edges matched exactly; transfer took2.56s,32 subsequent CFR+ updates averaged1.177s/update, peak allocated memory was29.524GiB, and the test export occupied2.381GiB and reloaded identically. The original construction-checkpoint checksum was unchanged. The test export was disposable scratch and was removed after verification.

Supervisor7709 resumed the saved stage16 build with23.673GiB free. The remaining8192-update solve is roughly2.7h of iteration time at the measured rate, plus checkpoints/export; evaluation follows automatically. No data collection, fits, comparison games or growth stages need repeating. The failed period from08:07 until this review was idle compute; the dashboard server itself stayed reachable. [Recovery receipt](../../data/pbs_final_growth_recovery_20261127.json).

## Final policy: first results, 27 November afternoon

The selected 2-by-2 continuation-game policy completed construction: **3,121,387 edges and 8,192 final CFR+ updates**. The build recorded12,760.9 seconds (3h32m41s) including construction/checkpoint/export work. The entered leaf-game gap is0.000412 utility units. That is convergence of the fixed surrogate game, **not** full-game exploitability.

### Initial independent attacker panel

Only **16 trajectories per seat per attacker** so far. All intervals below are95% sampling intervals.

| Attacker | P1 win% [95% CI] | P2 win% [95% CI] | Gap pp [95% CI] |
|---|---|---|---|
| N0: own D1 |49.509 [47.316,51.701]|49.934 [48.591,51.278]|0.557 [-2.014,3.128]|
| N1: minraise once, then D1 |51.461 [48.352,54.569]|48.107 [45.579,50.636]|0.432 [-3.575,4.439]|
| N2: minraise twice, then D1 |55.906 [52.349,59.463]|50.162 [46.901,53.422]|-6.068 [-10.893,-1.243]|

N0 uses exact-opening integration with suffix residuals; it currently has only9 P1 and3 P2 tail observations. N1/N2 use exact private-hand integration and action controls. The N2 point estimate is encouraging: forcing two low raises does not expose a large weakness in this small sample. It does **not** establish superiority over historical G50 or mean that exploitability is negative. The predetermined64/128/256 top-ups remain necessary, particularly for P2 and later-play uncertainty.

The earlier128-per-seat architecture comparison remains stronger evidence about **fitting** than about **playing strength**: the richer game lowered validation RMSE by20.9%, while its pooled paired win-rate advantage of0.808pp still includes zero. The final candidate also changes opening size and later solving, so its results cannot isolate the effect of richer leaves alone.

### Opening behaviour is still moving

These are probabilities from the deployable average strategy, integrated over opening hands:

| Final-tree CFR+ updates | High card | Pair |
|---:|---:|---:|
|128|56.00%|43.46%|
|512|50.18%|49.62%|
|1,024|40.90%|58.94%|
|2,048|28.44%|71.42%|
|4,096|23.18%|76.68%|
|8,192|25.97%|73.89%|

At8,192 the current iterate is29.17% high card versus25.97% in the average; almost all remaining mass is pairs (quads about0.14%). Thus there is no simple monotonic move toward either all-pair or all-high-card openings. A small objective gap can coexist with noticeable movement among near-indifferent strategies. This is evidence against treating one category percentage as the unique equilibrium opening rule; approximation at the frontier is another unresolved source of movement.

### Reporting failure and repair

At15:16UTC, `final_matches_16` stopped after saving its first three completed games. Its publisher assumed that a pool containing n records necessarily contained indices0 through n-1. Batched paths naturally terminate out of order, so that assertion was invalid. This was a reporting/orchestration bug; the frozen opening and all96 initial attacker trajectories were retained.

The replacement `pbs_final_matches.py` keeps the same players, scorer, task seeds and control variates. It reports only complete predetermined eight-game cohorts in both seats, retains sparse completed records on restart, and checks that every requested index is present before declaring completion. Shuffled-completion, sparse-restart and fixed-policy-identity checks passed. The legacy evaluator source remains unchanged because its hash is part of the frozen opening identity; no policy metadata was rewritten to conceal the repair.

Supervisor8366/worker8367 resumed at15:44UTC with21.24GiB free. The first resumed cohort reused all three saved match records; it advanced past the former failure and into later searches. A separate monitoring race was also found: immediately after `Popen`, `/proc/cmdline` can still be empty. Status checks now match the saved process start tick and the expected Python module in that case, rather than incorrectly displaying an active worker as exited.

The queue remains: G50/H152 matches at16 per seat, then all panels at64,128,256 with reports after each level. No opening rebuild or unrelated training is queued. [First-results receipt](../../data/pbs_final_first_results_20261127.json).

Verified at15:49UTC: supervisor and worker both alive, fresh later-search events and21.24GiB free. Dashboard publisher8552 serves18113/games; browser validation passed with no JavaScript errors, preserved zoom and a narrow-screen layout check. Head-to-head cohorts are still incomplete, so no balanced matchup estimate is reported yet.

## Added frozen opponents — 27 November, 16:15 UTC

The final candidate is displayed as **2x2_50**. The user requested additional
matches against **G100, G0 and A011**, alongside G50 and H152. The current
`final_attack_64` stage continues; the already-scheduled `final_matches_64`
stage now evaluates all five opponents. Subsequent128/256 stages top up the
same records. There is no final-policy or opponent-opening rebuild.

Each matchup is scored in both seats. The scheduler completes eight-index
cohorts across the opponents, giving preliminary results for every new pair
before concentrating on larger samples. It only publishes complete cohorts,
not the subset of trajectories that terminated quickly. Existing G50/H152
scores and seed streams are retained. The estimator remains exact private-hand
integration plus independent H152 rollout action controls, with95% sampling
intervals over public trajectories.

G100/G50/G0 share their saved opening and differ in later handoff rules. A011
uses its archived model and4096/2048/512 search schedule. One opening pass
extracts the needed branches for128 predeclared independent draws per seat;
these compact blocks are compressed, checksummed and reused at subsequent
sample milestones. A second pool serves indices128–255. The iterate draw stays
private and its block is retained through the frontier; caching does not expose
that draw or substitute an average policy.

The extension has its own manifest, preserving the final policy's frozen
identity. CPU checks cover seed continuity, unique task seeds, cache-subset
ordering, out-of-order completion and sparse restart. A two-game GPU smoke
check of the FINAL/A011 combination and cache round-trip is queued at the
start of the next matchup stage; its scores are excluded from production.
The current GPU worker is not interrupted for this check.

Both [balanced and seat-specific matrices](2026-11-26_01-00-00_frozen_policy_matchup_matrices.md)
and the [combined heatmap](2026-11-26_06-00-00_all_frozen_policy_matrix.md)
will incorporate completed cohorts. New pairings are initially blank, rather
than assigned estimates before games finish.

### Immediate indefinite matchup queue — 27 November, 16:24 UTC

The user requested these matchups now and indefinite top-ups, explicitly
including G50. At16:18 the previous worker was still active at100% GPU in
`final_attack_64`; unchanged head-to-head counts reflected scheduling, not
an idle GPU. That attacker stage has now been paused, retaining completed
trajectory records. It is not scheduled ahead of the matchups anymore.

The new persistent worker rotates **G50, H152, G100, G0 and A011** in both
seats. Initial cumulative target64 per seat increases by64 each cycle:
128,192,256,320,... **without a final cap**. Within each cycle, eight-index
cohorts give frequent completed score blocks. Existing results are reused,
and policies stay loaded between cycles. A011's cached128-per-seat opening
pools are shared across the corresponding top-ups. These are evaluations of
unchanged frozen policies; no fitting, opening rebuild or further attacker
panel is scheduled.

Supervisor9330 and worker9332 were confirmed running, with21.23GiB free;
dashboard publisher9333 exposes the indefinite schedule. At16:24UTC the
worker had entered real G0 matchup later solves at100% GPU utilization.
The first launch attempt raced the previous supervisor's exit, and was
retried successfully after it exited. The control helper now waits for
supervisor exit. All completed attacker and matchup records are retained.
Queue continuation was checked beyond256 samples; frozen policy identity
and seed streams still pass. The A011 engineering gate remains ahead of
that opponent's first production games, rather than delaying the initial
fixed-policy matchup cohort.

### Focus narrowed to G0 and G50 — 27 November, 22:58 UTC

At the user's request, only **2x2_50 vs G0** and **2x2_50 vs G50** receive
further games. Both already have264 completed trajectories per seat. The
indefinite queue continues toward320,384,448,... in eight-index cohorts,
reusing all saved results and unchanged policy/seed identities. G100, H152
and A011 top-ups are paused; their existing scores remain in the matrices.
The unfinished new A011 opening-pool solve was stopped, while completed
opening caches and all256-per-seat A011 results were retained.

## 28 November review: precise ties and convergent opening behaviour

At20:58UTC the focused queue remained healthy: supervisor12806/worker12808,
GPU100%,18.49GiB free. It had completed2,712 trajectories per seat against
both G0 and G50, progressing toward2,752. Other matchups remained paused.
These are independent sampled public trajectories with compatible private
hands integrated and fixed H152 action controls, not just2,712 binary games.

| Opponent | Samples/seat | 2x2_50 P1 win% | 2x2_50 P2 win% | Balanced win% [95% CI] |
|---|---:|---:|---:|---|
| G50 |2,712|50.141|49.975|50.058 [49.966,50.149]|
| G0 |2,712|50.042|49.929|49.985 [49.891,50.080]|
| G100 |264|50.625|50.163|50.394 [50.105,50.683]|
| H152 |264|51.392|50.799|51.096 [50.755,51.436]|
| A011 |256|51.543|50.170|50.856 [50.471,51.242]|

This is persuasive evidence of a near tie against G0/G50 at the current
precision, rather than merely inconclusive wide intervals. Individual seats
are also near50%, so a large P1 gain is not being hidden by a large P2 loss.
The richer continuation game has not established a playing-strength upgrade
over G0/G50 despite its improved teacher-value fit. Its advantage against
H152 and A011 is supported in these fixed matchups. None of these results
certifies low true exploitability or ranks policies against all opponents.

### The openings are much closer than the historical labels suggested

Exact saved average-strategy frequencies, weighted by physical deal probability:

| Opening | High card | Specifically6-high | Pair |
|---|---:|---:|---:|
| Original-M large opening,8,192 updates |67.410%|—|32.443%|
| Refitted-M opening shared by G100/G50/G0 |27.166%|26.008%|72.689%|
| 2x2_50 |25.972%|25.017%|73.889%|

The original-M8k policy is **not G100/G50/G0**. The M refit already caused
the large shift toward pairs. Comparing2x2_50 with G0/G50 therefore compares
similar opening mixtures. The change in the complete marginal distribution
is4.908pp total variation; deal-weighted hand-by-hand total variation is
7.799pp. Category similarity is not proof of identical private-hand strategies,
but the differences are substantially smaller than the older67%-high-card
versus26%-high-card comparison.

In2x2_50, pairs33/44/55/66 account for73.014% of all openings. Low high cards
1–5 together account for0.955%; pairs11/22 together0.875%. Thus a fairly
stable qualitative structure **has** emerged: mostly mid/high pairs, plus a
substantial6-high range, very little of the other openings.

### What the private hands tell us

CPU-only extraction read just the compressed root probability rows; no new
searches, games or GPU work were required. Saved metadata hashes and row
normalization were checked.

| Hand-conditioned statistic | G0/G50 | 2x2_50 |
|---|---:|---:|
| Opens a pair given no pair in own hand |69.607%|70.671%|
| Opens6-high when holding a six |25.194%|24.236%|
| Opens6-high when holding no six |27.424%|26.377%|
| Holds a six given a6-high opening |61.537%|61.541%|
| Holds zero cards of the claimed pair rank, among pair openings |29.682%|29.303%|
| Holds one card of the claimed pair rank, among pair openings |30.801%|31.404%|

These findings rule out the simple description "claim whichever strong
combination you personally hold." Claims concern both hands; absence of a
personal pair does not make the combined-deal pair false. The policies mix
partially supported and unsupported claims and avoid making6-high a strong
signal that P1 holds a six. The almost identical conditional summaries add
evidence of common strategic structure, although they do not constitute a
validated human rule for every individual hand.

### Why4v4 is an imperfect reference, and next steps

The earlier M-series changed the opponent menu repeatedly while keeping B
as P1's late continuation. Its progress toward almost no high-card openings
was real under that setup, but could partly reflect B's continuation weaknesses.
The current policies change the continuation approximation and later resolving
as well. They are not successive iterations solving one unchanged full game.

There are also ten combined cards here rather than eight. Before observing
actions, any particular rank appears with probability90.580% versus82.872%;
a particular pair exists with probability56.324% versus40.711%. These exact
prior probabilities illustrate the changed game, not a proof that a particular
opening is optimal. Stronger continuation and different hand counts can change
the value of preserving low bids. Near-indifferent actions can also move a lot
in frequency for little value change; that remains a hypothesis until measured
with appropriate counterfactual continuation values.

More G0/G50 top-ups now have low marginal scientific value. The next useful
small-game analysis would compare opening action values **for the same hand**
under a common response/continuation setup, identifying robust recommendations
and near ties. Raw win rates conditional on the action chosen are confounded
by different hand ranges and would not answer that question.

Recommendation: preserve these as strong six-rank references and move the main
research effort toward a larger game, initially eight ranks/five cards each,
with straights specified explicitly. Private rank-multiset counts grow246→784
at eight ranks and6,175 at thirteen ranks. Dense hand-pair continuation storage
therefore grows about10x then630x relative to six ranks, before adding claims.
A direct thirteen-rank jump needs a compact continuation representation and
carefully selected public trees; uniform-four-ply dense storage cannot simply
be scaled up. Start from the simpler single-M/G50-style baseline, since the
richer2x2 model has not yet justified its extra cost in head-to-head strength.
No queue changes, new experiments or rental operations were performed in this
review; the focused indefinite evaluation remains running.

Evidence: [score snapshot](../../data/pbs_final_review_20261128.json),
[exact opening audit](../../data/pbs_opening_review_20261128.json),
`scripts/review_pbs_final_openings.py`, and the
[live consolidated matrix](2026-11-26_06-00-00_all_frozen_policy_matrix.md).
