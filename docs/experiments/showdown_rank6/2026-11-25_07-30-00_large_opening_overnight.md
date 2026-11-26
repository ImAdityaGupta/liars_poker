# Larger opening and stronger later solves

25 November 2026. User authorized launch after the solver optimization checks,
without waiting for further input. This is a frozen-M search experiment: no
neural fitting or new continuation matrix is involved.

## Questions

1. Do more opening edges and more CFR+ updates improve robustness to ordinary
   D1 and to the minimum-raise attackers that exposed weaknesses in C4?
2. Does the opening behaviour continue changing between 4,096 and 8,192 updates?
3. Can larger later solves remain practical with the optimized implementation?

The two new checkpoints share the same tree, M, later solver and evaluation.
Their comparison isolates final opening CFR+ compute. Comparisons with C2/C4
also change tree allocation and later compute, so are recipe comparisons.

## Frozen policy definition

| Component | Setting |
|---|---|
| Game | Six ranks, four suits, five cards per player; all 246 rank-count hands |
| Opening base | Uniform four-ply tree |
| Added opening budget | 2,097,152 edges; actual final tree **3,121,385 edges** |
| Growth | 16 stages, 16 selection updates per stage |
| Allocation | 50% ordinary reach / 25% P1 unilateral response / 25% P2 unilateral response; no uniform floor |
| Final opening solves | Save 4,096 and 8,192 updates on that same final tree |
| Later base | Two plies, up to 65,536 extra edges, maximum relative depth eight |
| Later growth | Four stages × 16 selection updates; ordinary entering reach, no uniform floor |
| Later final solve | 1,024 updates; inherited root gadget |
| Terminal tail | Full terminal solve with ten or fewer claims remaining |
| Leaves | Frozen projected learned M plus explicit CALL option |
| Execution | Follow the solved plan until its frontier; then resolve |
| Averaging | Linear own-reach average; retain compatible real-action regrets, restart averages after growth |

Opening selection was already completed during the full-size operational smoke.
Its verified 32-update checkpoint is reused. We retain those 32 final-tree
updates, continue to 4,096, export, then continue the same state to 8,192.
The retained selection regrets provide a warm start; they do not enter the new
played average. This short selection phase is only 256 updates in total.

## Implementation and validation

See [solver optimization study](2026-11-25_05-50-00_large_tree_solver_optimization.md).
The isolated optimized solver keeps full hand support, float32 arithmetic,
alternating updates and the same leaf game. Its final 3.12M-edge benchmark is
0.163 seconds/update at 27.39 GiB peak allocated GPU memory.

The production handoff smoke uses the actual full-size saved opening, both
protected-seat orientations, the full 64k/1,024 later budget, repeat-query
consistency, legal normalized action rows, and complete games against the
minimum-raise-then-D1 attacker. The launcher refuses to proceed without that
gate passing under the exact production code/recipe hashes.

Protected later selection uses ordinary reach. The 50/25/25 rule is applied to
the unprotected opening; we have not silently extended the deviation-selection
formula to a different root-gadget game.

## Evaluation and queue

- Fresh `StableActualD1` queries the actual committed policy, including later
  solves. No hidden sampled CFR iterate is exposed: these policies play a saved
  reach-weighted average.
- Also score one or two forced minimum raises on the attacker's own turns,
  then the same D1. Prefix counts include P1's opening where applicable.
- Each sampled public trajectory integrates all compatible private hand pairs.
  Auxiliary hybrid152k rollouts (256 per action; fixed coefficient one) supply
  unbiased action control variates. They do not supply the defender or attacker
  action probabilities.
- Score 16 trajectories/seat/prefix for the 8,192 checkpoint, then the 4,096
  checkpoint. Increase every panel to 64, then add 64 per pass indefinitely.
- Within a checkpoint, rotate ordinary D1 / N=1 / N=2 and both seats so early
  results cover all panels. Reuse the opening and handoff/attacker caches within
  each pass. Each completed trajectory is saved atomically.
- Display individual seat win rates and 95% sampling intervals. The combined
  attack gap is `100 - P1 win% - P2 win%`, in percentage points. It is not an
  exact exploitability certificate. Prefix attackers need not dominate D1.
- C2/C4 reference scores remain visible. The historical policy artifacts and
  scores are preserved; their old evaluation queues remain paused.

## Runtime, storage and observability

About 22 minutes of fixed-tree GPU updates is projected from the final benchmark,
plus checkpoint loading/saving, two exports and integration work. This is a
build estimate, not an estimate for the full evaluation campaign: later-root
frequency determines evaluation cost. Timings and completed trajectories are
reported directly rather than assuming a fixed games/second rate.

The rolling compressed checkpoint is saved roughly every 2,048 updates and at
both publication boundaries. Both playable exports are compressed losslessly
and verified on reload. No new continuation tables or per-game disk policies
are retained. About 29 GiB was free before production; temporary checkpoint
replacement needs space alongside the previous checkpoint.

- Dashboard: **http://localhost:18113/**; earlier dashboard at `/history`.
- VM: 61054688, same current 5090.
- Run: `/root/liars_poker/artifacts/pbs_sog_learning_lab_20261121/large_opening_20261125`.
- Definition: `manifest.json`; code and frozen-source hashes included.
- Build state: `checkpoint.pt.zst`, `checkpoint.pt.json`, `opening_curve.jsonl`.
- Policies: `opening_4096/`, `opening_8192/`; `complete.json` appears after verification.
- Scores: `eval_4096/n{0,1,2}/` and `eval_8192/n{0,1,2}/`.
- Operations: `owner.json`, `worker.json`, `status.json`, `queue.json`, worker logs.

No laptop download of the multi-GiB policies is part of this launch.

## Results log

### Archived score update: 26 November

These are the final saved historical pools when evaluation moved to M refitting
and then G50. Ordinary D1 uses the subsequently validated exact-opening/CALL
residual estimator on the same saved games. N=1/2 retain the original action
control estimator. This table supersedes the earlier ordinary-D1 precision in
the original results plot; no additional historical games were generated.

| Opening updates | Attacker N | Games/seat | P1 win % [95% CI] | P2 win % [95% CI] | Gap, pp [95% CI] |
|---:|---:|---:|---:|---:|---:|
| 4096 | 0 | 256 | 49.519 [48.990,50.049] | 50.064 [49.944,50.185] | 0.416 [-0.127,0.960] |
| 4096 | 1 | 256 | 49.864 [48.848,50.881] | 48.229 [47.261,49.196] | 1.907 [0.504,3.310] |
| 4096 | 2 | 256 | 51.676 [50.576,52.775] | 49.210 [48.283,50.137] | -0.886 [-2.324,0.553] |
| 8192 | 0 | 320 | 49.892 [49.390,50.393] | 50.086 [49.976,50.196] | 0.023 [-0.490,0.536] |
| 8192 | 1 | 320 | 49.261 [48.368,50.154] | 48.870 [48.084,49.657] | 1.868 [0.679,3.058] |
| 8192 | 2 | 320 | 51.541 [50.545,52.537] | 47.823 [46.902,48.744] | 0.636 [-0.721,1.993] |

The ordinary-D1 estimate is near zero at 8192, but N=1 exposes a positive gap.
Opening convergence against the surrogate game has not removed all full-game
weakness. More opening updates do not establish uniform improvement across
these attackers. N=2 especially changes the seat balance; its combined gap
must be read alongside each seat's individual win rate.

Historical 8192 is restored on the [live dashboard](http://localhost:18113/).
Its N=0/1/2 unresolved-tail counts are respectively 194/24, 305/159 and 285/212
for defender P1/P2, out of 320 each. Actual played defender paths outside the
opening are only 90/1, 255/69 and 263/142. The difference arises because D1
also queries hypothetical replies outside the opening. These two quantities
are now labelled separately, consistently across candidates. The exact-opening
counter and saved replay agree on the ordinary-D1 counts.

Full newer comparisons are preserved in the [refit report](2026-11-25_16-06-55_refitting_m_from_large_opening_and_pbs_conditioning.md)
and [G50 report](2026-11-25_23-35-00_gadget_regularization_and_range_conditioned_m.md).
The archived [five-candidate report](2026-11-24_03-35-00_five_frozen_matrix_search_candidates.md)
and [minimum-raise report](2026-11-25_02-00-00_minraise_prefix_attackers.md)
retain the earlier C1-C5 results. Dashboard navigation changes do not remove
these policies or scored games.

No new playing-strength conclusion is available from the optimization smoke.

### Launch reporting correction

The first production attempt stopped at its first behaviour-report event: the
setup function's third output is a CUDA hand-count tensor, not the claim-category
labels. That error was in the new reporting adapter, after the numeric updates.
The original grown tree and32-update checkpoint remained intact. The retry owner
was stopped; its manifest and logs were preserved. Category labels now come
directly from the game rules. The integration gate now exercises this exact
telemetry function and validates category totals, serializability and69 outputs,
in addition to replaying the complete handoff/game checks.

### Corrected launch, 07:36 UTC

The expanded regression gate passed in136.94s. Queue owner331279 and dashboard
331213 launched on the existing VM. The dashboard was checked in a real browser:
reference scores render, axes are labelled, the attacker selector works, and
interactive zoom survives refreshes. Build and scoring use separate supervised
workers; completed policies and per-trajectory scores survive a worker restart.

### Verified advancing, 07:38 UTC

Worker331280 resumed the actual3,121,385-edge tree and published update160
successfully. Its first128-update production block took21.99s
(**0.17177s/update**), close to the0.16263s stress benchmark. Category telemetry
and current/average opening curves are now visible. About23minutes of update
work is projected for the full8,192 phase, plus checkpoint/export overhead.
Evaluation is queued automatically after both verified exports; it has not
started at this entry. No strength result is claimed yet.

## Overnight review — 25 November, 14:30 UTC

**Both policies finished and evaluation is advancing. The larger recipe is
promising, but doubling opening updates has not produced a clear whole-game
improvement.** The fixed opening CALL/M game is solved much more accurately at
8k; that distinction matters for interpreting the results below.

### What completed

- Corrected build started at 07:36:56 UTC. The verified 4,096-update policy was
  saved at 07:52:20; the verified 8,192-update policy at 08:07:47. Total elapsed
  build time was **30m51s**, including loading, checkpointing and two exports.
- The two policies use the **same 3,121,385-edge opening**. The 8k policy
  continues the 4k solver trajectory and its linear reach-weighted average.
  Their later-solving recipes and frozen M are identical.
- At the frozen 14:29:34 analysis snapshot, **2,460 public trajectories** had
  completed: 192 per seat/attacker for 4k, and 218 for 8k. Each integrates
  compatible private hands; these are not 2,460 ordinary binary game outcomes.
- The queue was extending 8k to 256 per panel, then does the same for 4k and
  continues precision top-ups. No further failure was observed after the
  reporting correction documented above. About **15.5 GiB** was free.
- Both playable exports and the rolling 8k resumable checkpoint are saved.
  This review did not change or pause the queue.

### Individual whole-game scores

Numbers are defender win percentages with **95% sampling confidence intervals**.
N=1/2 means the attacker first makes one/two minimum raises on its own turns,
then uses the policy's fresh D1. Gap is `100 - P1 win% - P2 win%`, in percentage
points; lower is better. The controls and integrated-hand scoring are unchanged.

| Opening updates | Attacker | Trajectories/seat | P1 win% [95% CI] | P2 win% [95% CI] | Gap, pp [95% CI] |
|---|---|---:|---:|---:|---:|
| 4,096 | D1 | 192 | 49.459 [48.565, 50.354] | 50.675 [50.014, 51.335] | -0.134 [-1.246, 0.978] |
| 8,192 | D1 | 218 | 50.013 [49.099, 50.926] | 50.771 [50.226, 51.316] | -0.784 [-1.848, 0.280] |
| 4,096 | N=1 then D1 | 192 | 49.337 [48.152, 50.522] | 48.330 [47.195, 49.466] | 2.333 [0.692, 3.974] |
| 8,192 | N=1 then D1 | 218 | 49.489 [48.399, 50.579] | 48.747 [47.743, 49.750] | 1.764 [0.283, 3.246] |
| 4,096 | N=2 then D1 | 192 | 51.806 [50.670, 52.942] | 48.925 [47.849, 50.002] | -0.731 [-2.296, 0.833] |
| 8,192 | N=2 then D1 | 218 | 51.440 [50.132, 52.748] | 47.623 [46.504, 48.743] | 0.936 [-0.786, 2.658] |

![Individual seat scores and combined gaps, including C2/C4 references](figures/2026-11-25_large_opening_scores.png)

The dashed 50% seat-score line is a visual reference, not an established value
of either seat at equilibrium. A negative combined gap does not mean negative
true exploitability: these are restricted attackers, which can themselves lose.
Ordinary D1 is still saturated. The positive N=1 gaps show why the prefix tests
remain useful. Also inspect individual seats: a strong P1 score can conceal a
poorer P2 score in the combined number.

### Does 8k beat 4k?

Use the **same first 192 public random seeds per seat**, rather than subtracting
the unequal-length full-sample estimates above. The attacker is recomputed for
each policy: this compares each policy against its own attacker, not both
against a single frozen opponent.

| Attacker | P1 win change, pp [95% CI] | P2 win change, pp [95% CI] | Combined gap change, pp [95% CI] |
|---|---:|---:|---:|
| D1 | +0.391 [-0.718, 1.501] | -0.006 [-0.575, 0.562] | -0.385 [-1.632, 0.862] |
| N=1 then D1 | +0.282 [-0.823, 1.387] | +0.550 [-0.457, 1.557] | -0.832 [-2.327, 0.663] |
| N=2 then D1 | +0.028 [-0.927, 0.983] | **-1.138 [-2.217, -0.060]** | +1.110 [-0.330, 2.551] |

Positive seat changes favour 8k; positive gap changes favour 4k. **No combined
comparison clearly identifies a winner.** The P2/N=2 regression is a warning,
but its interval only narrowly excludes zero and these are exploratory multiple
comparisons, without a multiplicity adjustment. We should not declare a general
regression from it.

### What improved relative to C2/C4?

| Attacker | C2 gap, pp [95% CI] | C4 gap, pp [95% CI] | New 4k gap | New 8k gap |
|---|---:|---:|---:|---:|
| D1 | 0.322 [-0.266, 0.910] | -0.628 [-1.783, 0.527] | -0.134 | -0.784 |
| N=1 then D1 | 3.589 [0.988, 6.191] | 2.231 [0.278, 4.185] | 2.333 | 1.764 |
| N=2 then D1 | 0.315 [-1.687, 2.316] | 3.544 [0.554, 6.534] | -0.731 | 0.936 |

Historical prefix panels have 128 trajectories/seat; historical ordinary D1 has
853 for C2 and 192 for C4. On the **128 matched seeds**, new 4k reduces the N=2
gap relative to C4 by **3.984 pp [0.872, 7.096]**. The corresponding 8k reduction
is 2.750 pp [-0.568, 6.068]. This is encouraging for the new recipe, particularly
4k, but does not establish superiority over C2 or across all attacks.

This comparison changes opening edge count, allocation, growth stages and later
search budget together. It cannot isolate which change helped. Only the new
4k-versus-8k comparison isolates additional opening updates.

### The key diagnostic: convergence of which game?

The saved fixed-opening best-response diagnostic gives:

| Opening updates | CALL/M-game gap, utility units | Converted win-rate gap, pp |
|---|---:|---:|
| 4,096 | 0.000990157 | **0.049508** |
| 8,192 | 0.000343235 | **0.017162** |

Utilities use -1/+1, so the conversion is **50 times the utility gap**, not 100.
This diagnostic measures the average policy in the **fixed truncated opening
game with its CALL/M leaves**. It is not whole-game exploitability and must not
replace the actual-play scores.

Nevertheless, this is strong evidence that extra updates are doing their
intended optimization job: the opening-game residual falls by about **2.9x**.
The lack of a corresponding whole-game gain suggests that simply solving this
same approximate game harder may have diminishing value. Frozen M accuracy,
where the tree ends, and consistency with the actual later policy are plausible
limits. These results do not yet distinguish among those explanations.

### How the opening changes

| Opening updates | High card | Pair | Hand-weighted action entropy |
|---|---:|---:|---:|
| 4,096 | 65.241% | 34.595% | 2.300 bits |
| 8,192 | 67.410% | 32.443% | 1.982 bits |

![Opening category probabilities and entropy over fixed-tree CFR+ updates](figures/2026-11-25_large_opening_behaviour.png)

These are exact summaries of the saved strategy, not sampled game frequencies.
The played average shifts **2.17 pp toward high card** and becomes less mixed.
Across all 69 exact opening claims, the two marginal action distributions have
**11.48 pp total variation**: changes among individual ranks are substantially
larger than the category changes alone suggest. The current iterate at 8k is
69.01% high card; the played average still trails it.

Changing action frequencies do not by themselves prove that the policy remains
far from equilibrium in its solved game. Near-indifferent alternatives can have
different mixtures despite a small value gap. The remaining question is whether
those alternatives have different consequences under actual continuation play.

### Which tests reach later play?

For 8k, the fraction of sampled public trajectories with at least one played
defender decision outside the saved opening is:

| Attacker | Defender P1 | Defender P2 |
|---|---:|---:|
| D1 | 28.44% | 0.00% |
| N=1 then D1 | 78.44% | 20.64% |
| N=2 then D1 | 83.03% | 42.20% |

This confirms that the prefix tests exercise materially different continuations.
It does **not** establish that all extra losses arise after handoff: forcing
raises also changes the opponent and the ranges inside the opening. These are
public-trajectory coverage rates, not independently estimated physical-deal
probabilities. Attacker lookahead may query additional branches too.

### Cost and next decision

The saved scoring records account for roughly **6h16m** of evaluation work at
this snapshot, compared with the 31-minute build. Auxiliary action-control
rollouts account for about 145 seconds, **under 1%** of that scoring time. They
are not the main remaining cost; building/querying the actual search policies
and their attackers is.

Finish the already scheduled precision top-up. The most informative follow-up
appears to be a focused P2/N=2 diagnostic comparing predicted continuation values
with the actual handoff policy on matched encountered histories. That would help
separate a continuation mismatch from edge allocation or insufficient later
search. It is a recommendation only: **no new diagnostic or training job was
started during this review**.

### Reproduction and evidence

- Local compact results: [JSON analysis](../../data/pbs_large_overnight_20261125.json).
- Read-only collection: `scripts/collect_pbs_large_review.py`.
- Offline score/paired-CI/plot computation: `scripts/analyze_pbs_large_overnight.py`.
- Raw local snapshot: `artifacts/large_solver_20261125/overnight_snapshot.json`.
- Frozen snapshot timestamp: 2026-11-25T14:29:34Z. Later dashboard values can
  differ because scoring continues.
- Intervals use the sample variance of controlled public-trajectory scores;
  paired differences use matching seeds, and the two seat estimates are
  combined with their separate sampling variances. They cover scoring noise,
  not uncertainty about the strength of the attacker family.

## Follow-up: opening coverage, M, and larger trees

Read-only calculations using the same 14:29 snapshot; no GPU experiment or
queue change. Reproduction: `scripts/estimate_pbs_opening_scale.py`.

### Actual played-path coverage counts

| Opening updates | Attacker | P1 trajectories beyond opening | P2 trajectories beyond opening |
|---|---|---:|---:|
| 4,096 | D1 | 62/192 (32.29%) | 2/192 (1.04%) |
| 4,096 | N=1 then D1 | 151/192 (78.65%) | 40/192 (20.83%) |
| 4,096 | N=2 then D1 | 159/192 (82.81%) | 84/192 (43.75%) |
| 8,192 | D1 | 62/218 (28.44%) | 0/218 (0.00%) |
| 8,192 | N=1 then D1 | 171/218 (78.44%) | 45/218 (20.64%) |
| 8,192 | N=2 then D1 | 181/218 (83.03%) | 92/218 (42.20%) |

This counts at least one defender action outside the original opening, not
the number of solver invocations. Attacker lookahead can trigger hypothetical
solves, and cached solves can serve several trajectories. For example, 8k P2
against D1 has zero such played paths but 16 newly requested solves in its
scoring records. These coverage rates also are not importance-weighted physical
deal frequencies. M can affect early choices even in games that never reach
the frontier, through the value of alternatives considered during planning.

### Exact public topology counts

Because claims strictly increase, a length-j raise history corresponds to one
of `choose(69,j)` subsets. With the code's edge convention, a uniform depth-d
opening has:

`E(d) = sum(j=1..d, choose(69,j)) + sum(j=1..d-1, choose(69,j)) + choose(68,d-1)`.

The terms are raise edges, interior CALL edges, and forced CALLs at depth-d
histories whose last claim is the maximum. Artificial frontier CALL/M options
are not included in this public-edge counter, but do consume solver state.

| Uniform opening depth | Public nodes | Counted edges | CALL/M frontier nodes |
|---|---:|---:|---:|
| 2 | 2,416 | 2,552 | 2,278 |
| 4 | 919,311 | **1,024,235** | 814,385 |
| 6 | 132,035,296 | **154,617,246** | 109,453,344 |

The four-ply count reproduces the actual saved opening exactly. Uniform six-ply
is about151 times uniform four-ply and49.5 times the current selective opening.

### Capacity estimates, not new benchmarks

Measured 3.12M-edge update-loop peak is27.39GiB; growth peaked around28GiB.
The current full-support float32 layout therefore already approaches the32GiB
5090's capacity. Extrapolating its measured bytes per edge gives:

| Edges | Approximate GPU memory with similar layout | Linear compute-only projection for4,096 updates |
|---|---:|---:|
| Current3.12M | 27.4GiB measured | 11.7min from measured sustained update rate |
| 10M | 88GiB | 38min |
| 100M | 877GiB | 6.3h |
| Uniform6,154.62M | 1.33TiB | 9.7h |

The estimates exclude growth, checkpoint/export work and any new data-transfer
overhead. Shape, action counts and frontier fraction can change the constants;
these are not promises about achievable runtime. The28GiB growth peak also
shows why reserving only the update-loop footprint is insufficient.

Even **one float32 number per edge and hand** costs9.16GiB at10M edges and
91.64GiB at100M. We currently need regrets, averages, probabilities, per-node
reach/value workspaces and frontier state. M itself is only15.93MiB.

Ten million edges is a plausible engineering target with substantial state
compression, partitioning/streaming or more memory. It is not a safe parameter
increase on the current implementation. A hundred million or uniform six-ply
requires a much larger change. Low-probability hand compression may help deeper
subtrees, but needs evidence and error accounting; it is not an existing capacity
gain for the full-support opening solver.

The current M source and a concrete range-weighting example are now recorded in
the [M explainer](../../explainers/learned_continuation_matrix_and_call.md#which-m-is-in-the-25-november-large-opening-experiment).

### Distinguishing saved-policy storage from solving memory

The1.33TiB figure above is an extrapolation of the current all-resident solver,
not a lower bound on final policy storage. A closer code-derived breakdown for
uniform six-ply is:

| Object, float32 | Dense size |
|---|---:|
| Real-action policy probabilities, both seats | 141.69GiB |
| P1 handoff bounds at9,657,648 five-claim anchors | 8.85GiB |
| P2 handoff bounds at109,453,344 six-claim frontiers | 100.31GiB |
| These exported numeric arrays together | 250.85GiB |

This excludes topology metadata. The current Python history dictionaries would
also need replacement with implicit combinatorial indexing or compact indices.
Forced CALL action rows can be represented implicitly, saving10.35GiB of the
probabilities without changing behavior.

**An exact further opportunity:** P2's handoff anchor at a uniform six-ply
frontier is an artificial P1 CALL/M decision. The exported bound is P1's best
response at that leaf, conditional on each P1 hand. It can be reconstructed
directly as the maximum of the CALL and M row expectations against P2's own
reach, with the existing compatibility normalization. Thus those100.31GiB need
not be stored: retain frozen M and recover P2's reach from the saved prefix
policy. This follows from `export_large_engine` and `CommittedPlan.summary`;
the alternative export path is not yet implemented or validated.

After those two exact eliminations, the remaining float32 policy/bound arrays
are about140.20GiB before compression. Quantizing probabilities to16bits while
keeping the remaining bounds float32 would make this roughly74.52GiB before
compression, but quantization is a policy approximation requiring validation.
Lossless compression could help separately; the current8k export compresses
5.34GiB of arrays to3.11GiB, with no guarantee that six-ply has the same ratio.
Final policy blocks can be read from CPU memory/disk on demand rather than
loading the entire export into GPU memory.

The training difficulty is different. In the current dense representation,
real-action and frontier regrets/averages alone total684.61GiB at six-ply,
before probabilities and scratch space. Temporary reaches/backups can be
computed in bounded subtrees, and explicit probabilities can be reconstructed
from regrets. But preserving exact global alternating CFR+ still requires
access to persistent state. Streaming hundreds of GiB each update can dominate
runtime; doing many updates per loaded subtree changes the update schedule and
requires separate correctness/convergence testing. No full-size allocation or
new training run was attempted to obtain these arithmetic estimates.
