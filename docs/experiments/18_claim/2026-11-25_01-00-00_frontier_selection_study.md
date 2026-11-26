# Which frontier should we expand? Exact 18-claim selection study

**Completed 25 November, 01:18 UTC.** Forty selection configurations and 34
individual expansion trials, with exact whole-game scoring. Timed finite runners
totaled **744.5 seconds (12.4 minutes)**, excluding process startup, correctness
checks, failed checks, implementation and analysis. No long run remains active.
The existing 5v5 C2/adaptive evaluation remains paused with its state preserved.

## Main findings

1. **Keep the played average and selection average separate.** Restarting the
   published average is useful; discarding historical coverage when choosing
   branches can be harmful. At about 4,096 edges, ordinary reach with a fresh
   16-update selection average gives **43.05%** gap, versus **7.99%** when
   selection uses historical averaging. Both publish fresh final averages.
2. **More selection updates can make coverage worse.** Four rather than sixteen
   updates gives 10.70% for reach and 5.60% for damage, versus 43.05% and 11.75%.
   This is evidence that spending longer solving the approximate game can select
   inferior trees, not evidence against longer solves on a fixed final tree.
3. **Self-play misses useful attack paths.** On the reach-built anchor, its three
   best tested additions have zero ordinary reach and reduce gap by 0.53–0.56 pp
   each. Exact-response and damage scores identify them.
4. **There is no universally best score or simple mixture.** On the better anchor,
   the best single addition improves gap by 0.90 pp despite zero damage score.
   The tested fixed 50/25/25 reach/damage allocation often performs poorly.
5. **Cheap coverage protection is competitive.** A 10% uniform action component
   used only to calculate selection reach gives 8.67% at 4,096 edges, without an
   oracle attack. It is a useful candidate, not a proved replacement for damage.

These are single deterministic GPU builds with exact evaluation, not sample
means with confidence intervals. Numerical tie-breaking and changed growth
schedules can alter the selected topology. The experiment deliberately focuses
on gaps well above zero and does not establish transfer to 5v5.

## Question

Does selecting likely attack paths produce better trees than self-play reach?
Can we distinguish a useful public branch from one which is merely common?
This follows the [persistent solver study](2026-11-25_00-00-00_persistent_growing_cfr.md).

The user requested avoiding the near-zero exploitability regime. Initial edge
budgets are 2,048, 4,096 and 8,192, starting at 206 edges. If a budget already
approaches zero, concentrate subsequent diagnostics on the lower budgets.

## Fixed settings and interpretation

- Ordinary 18 claims, ten private rank-count hands per seat; exact deck compatibility.
- Deterministic alternating CFR+ over all expanded public edges and private hands.
- Expand a selected frontier by two full plies; maximum depth twelve.
- Eight growth stages, initially sixteen updates between stages.
- Retain existing real and unchanged frontier regrets; restart averaging after growth.
- Publish the final tree at 512 and 2,048 additional updates.
- Also cold-solve every saved final topology for 2,048 updates. This gives the
  cold control a discovered tree for free and is a topology diagnostic, not a
  matched lifetime-compute competition.
- Fixed M equals the exact payoff of uniform legal-action continuation. The played
  policy follows that completion after its first frontier CONTINUE. No neural
  fitting, recursive resolving or root gadget in this testbed.
- Whole-game gap uses unrestricted exact best responses, not sampled games or D1.
  We also report the restricted CALL/M gap, which can be misleadingly small.

The fixed continuation is known exactly. The problem being exposed is strategic
freedom omitted beyond the frontier, not noisy value estimation.

## Selection methods

| Method | Priority | Added-edge budget allocation |
|---|---|---|
| Reach | Current average pair's frontier reach | 100% ordinary |
| Restricted response | Responses inside the current CALL/M game | 50% ordinary, 25% each unilateral response |
| Exact response | Unrestricted whole-game responses to the completed policy | 50% ordinary, 25% each unilateral response |
| Attack damage | Root-weighted benefit of changing the assumed continuation at each frontier | 50% each seat's continuation damage |

All scores integrate hidden opponent hands before action maximization. Tied
maximizing actions split their probability for coverage. Quotas count added
edges, not selected nodes; duplicates are removed and remaining budget is pooled.
No cost division is used in this first screen. Zero-score branches are not
selected merely to fill the budget. Actual edge counts and timings are reported.

Attack damage uses the difference between exact suffix-response and fixed-profile
counterfactual values, weighted by the responding player's reach along its full
best response. The opponent's reach and deal probabilities are already present
in those counterfactual values. Their sum can exceed whole-game improvement if
the attacker sacrifices value earlier to reach those opportunities. They are **not** a promise
that expanding that branch will reduce equilibrium exploitability by this amount.

## Validation and efficiency

New tests reconstruct each oracle attack as a legal behavioral policy and check
that its realized value equals the exact best-response backup. They also check
selection is read-only, ordinary reach agrees between the full and sparse trees,
suffix response values do not fall below fixed-profile values, and expansion cost
matches the actual added edge count. GPU checks precede the production screen.

Selection, CFR updates, construction and scoring are timed separately. Whole-game
oracle selection is intentionally diagnostic and its runtime is included. The
main practical comparison is gap against total construction/selection/solve time,
as well as gap against edges. No claim of larger-game scalability follows from
having an oracle on eighteen claims.

## Planned follow-ups after inspecting the screen

1. Compare 4/16/64 selection updates for promising rules at non-saturated budgets.
2. On saved intermediate trees, trial a small diverse shortlist of individual
   expansions. Compare each against extra solving on the unchanged tree, with
   fresh averages and equal update budgets. Record actual exact-gap changes and
   their relationship to the predicted scores; include edge costs.
3. Keep any conclusions conditional on this completion model and small game.

## Live record

The following records document implementation, checks and adaptive follow-ups.
All are now complete. Existing 5v5 C2/adaptive evaluation remains paused; its
policies and partial scores are preserved.

Code: [selection](../../../scripts/pbs18_selection.py),
[runner](../../../scripts/run_pbs18_selection.py),
[tests](../../../tests/test_pbs18_selection.py).

### First screen completed, 01:00 UTC

All eleven initial CPU/CUDA checks passed. A logging-field collision stopped the
first launch before any results were produced. It was fixed, all four complete
run/save/score paths were smoked, and the production screen completed in **181s**.

Exact whole-game gap after 2,048 final updates:

| Target edge budget | Ordinary reach | Restricted response | Exact response | Attack damage |
|---:|---:|---:|---:|---:|
| 2,048 | 42.65% | 60.99% | 59.97% | 59.65% |
| 4,096 | 43.05% | 43.15% | 34.96% | **11.75%** |
| 8,192 | 3.21% | 8.45% | 1.04% | **0.195%** |

Actual counts differ by at most two edges. Each grown policy costs approximately
7–10 seconds for construction, selection and its final solve. Cold-solve gaps at
4,096 edges are 43.22%, 43.56%, 29.43% and 12.79% respectively: the broad advantage
of damage selection is not merely a warm-start effect. At 2,048 edges that rule
is worse than reach, so there is no evidence of universal dominance.

The 8,192-edge damage arm is already too close to the low-gap regime for our
main interest. Follow-ups use 4,096 and 5,714 edges. We will vary selection updates
4/16/64 and directly probe individual additions. We also added a cheap candidate:
**continuation exposure**, which excludes frontier visits where the actor chooses
CALL. Its response variant uses 50/25/25 quotas and the restricted responder's
optimal CALL/CONTINUE gate. This is an adaptive follow-up, not a preregistered
conclusion; four CPU/CUDA selector tests, including a forced-CALL check, passed.

[Raw first-screen results](../../data/pbs18_selection_main_20261125.json).

### Selection updates expose a feedback problem, 01:07 UTC

At 4,096 edges, ordinary reach gives 10.70% / 43.05% / 43.00% exact gap with
4 / 16 / 64 updates before each growth. Damage selection gives 5.60% / 11.75% /
12.84%. More preliminary solving is not automatically useful: it may concentrate
the approximate policy before useful regions have been expanded. This is a
hypothesis being checked, not a demonstrated mechanism yet.

Added two cheap diagnostics: (a) retain the historical average **for selecting
branches**, then reset the published final average; (b) compute reach under a
policy with 10% uniform action exploration at each expanded decision. The latter
changes selection only, not CFR training or the final played policy. It differs
from adding a constant floor to every frontier score, which does not change the
positive-score ordering.

Budgets in this study are separately constructed trees: each has eight growth
stages with differently sized additions. A worse score at a larger budget is
not an example of adding edges to the exact same trained policy and necessarily
making it worse. Selection updates also change topology. Cold-solve results help
separate topology from the final retained training state.

### Correction to a diagnostic assertion, 01:10 UTC

The first single-expansion probe exposed an overly strong check: we had asserted
that summed frontier gains cannot exceed the whole-game response gain. That is
false when the attacker sacrifices value earlier to access a profitable suffix.
The score formula itself was unchanged; the exact attack still passes the
independent realized-value versus best-response-backup check. Removed the invalid
bound and instead check each suffix response against its fixed-profile value.
The completed selection tables are unaffected. The finite queue stopped safely
before any single-branch trial, retaining all completed screens; it is resumed
after revalidating the failing anchor.

## Completed comparison at the useful middle budgets

Every entry below publishes a fresh average of 2,048 final updates, retaining
regrets during growth. Selection updates are additional, before each of eight
growth stages. Target budgets are rounded: most actual sizes differ by at most
two edges. **Reach/64 at the 5,714 budget only uses 5,278 edges**, because no
further positive-score eligible branches fit; its underfill is reported rather
than silently filled with arbitrary zero-score branches.

| Selection rule | Updates per growth | Selection averaging | Gap at ~4,096 edges | Gap at ~5,714 edges |
|---|---:|---|---:|---:|
| Ordinary reach | 4 | Fresh | 10.700% | 8.466% |
| Ordinary reach | 16 | Fresh | 43.050% | 38.886% |
| Ordinary reach | 64 | Fresh | 43.000% | 42.767% (5,278 edges) |
| Ordinary reach | 16 | **Historical** | **7.988%** | **6.127%** |
| Reach with 10% uniform actions | 16 | Fresh | 8.671% | 8.474% |
| Reach with 10% uniform actions | 64 | Fresh | 24.141% | 5.039% |
| Restricted-response 50/25/25 | 16 | Fresh | 43.148% | 43.154% |
| Exact-response 50/25/25 | 16 | Fresh | 34.965% | **3.920%** |
| Attack damage | 4 | Fresh | **5.603%** | 8.469% |
| Attack damage | 16 | Fresh | 11.751% | 6.551% |
| Attack damage | 64 | Fresh | 12.844% | 7.203% |
| Attack damage | 16 | Historical | 11.226% | 6.746% |
| 50% reach / 25% each damage | 4 | Fresh | 28.774% | 7.800% |
| 50% reach / 25% each damage | 16 | Historical | 41.361% | 5.643% |
| CONTINUE exposure only | 16 | Fresh | 43.369% | 32.272% |
| CONTINUE-exposure response mixture | 16 | Fresh | 43.736% | 37.287% |

![Selection, coverage and cold-solve controls](../../figures/pbs18_selection_controls_20261125.png)

### How to interpret this without overstating it

- The original persistent study generated its tree using **historical averaging**.
  The first screen here used fresh selection averages. Therefore its 38.89% reach
  result is not a regression of the identical old 5.24% policy. The historical
  selection control recovers a comparable 6.13% at this budget, with slightly
  different topology/ties. Compare methods within their stated selection recipe.
- At 4,096 edges, cold-solving the historically selected reach tree gives 7.86%,
  versus 43.22% for the fresh-selected reach tree. The coverage difference survives
  removing the retained training state. Damage/4 gives 5.28% cold versus 5.60% warm.
- At 5,714 edges, historical-reach cold gives 3.21% versus 6.13% warm, while exact
  response gives 4.20% cold versus 3.92% warm. Retained regrets are not uniformly
  better on an already known topology. These controls get tree discovery for free.
- Within most fixed trees, moving from 512 to 2,048 final updates barely changes
  the actual gap despite making the restricted CALL/M solution more precise.
  Selecting and expanding different branches matters much more in these cases.
- Normalized channel scores and hard edge quotas were used for mixtures. A poor
  result does not refute all combinations of ordinary reach and vulnerability;
  it refutes treating this particular 50/25/25 recipe as an automatic improvement.

![Budget and selection-update sweeps](../../figures/pbs18_selection_20261125.png)

## Single-branch tests: scores versus actual improvement

We used two saved ~4,096-edge policies after 512 final updates. Each trial reloads
the same checkpoint, expands exactly one selected frontier by two plies, resets
averaging, and runs 256 then 1,024 updates. An unchanged-tree control gets the same
extra updates and averaging reset. Added edge counts differ and are retained in
the raw records; this is not an equal-walltime tournament between individual
branches. The shortlist combines top-ranked candidates from each score and
cost-diverse extras; correlations below are descriptive, not unbiased estimates
over all frontiers.

| Anchor | Tested additions | Rank correlation: ordinary reach | Restricted response | Exact response | Damage |
|---|---:|---:|---:|---:|---:|
| Reach-selected tree | 19 | −0.22 | −0.38 | **0.66** | **0.76** |
| Damage-selected tree | 15 | 0.32 | 0.30 | **0.52** | 0.48 |

On the reach-selected tree, histories 5, 9 and 3 (bitmask IDs) add 150, 133 and
168 edges and improve exact gap by 0.559, 0.558 and 0.527 pp. All three have
**zero ordinary reach**. On the damage-selected tree, history 16410 adds only
12 edges and improves gap by **0.904 pp**, despite zero damage score and 1.14%
ordinary reach. This is strong evidence for complementary blind spots, not for
using one scalar score everywhere.

The damage score estimates a suffix opportunity, not the benefit of a two-ply
expansion. It can overestimate what two extra plies repair, miss strategic
improvements unavailable to the current frozen-policy attacker, and miss the
interaction between several expansions. Even exact attacker information does
not solve the allocation problem by itself.

![Single-expansion priorities versus measured gain](../../figures/pbs18_selection_probes_20261125.png)

## Cost, checks and saved state

- Each typical grown candidate takes about **7–10 seconds** for construction,
  selection and its 2,048 final updates. Cold topology audits add roughly 5–7s.
- Across eight stages, ordinary selection takes about **0.03–0.05s**; full-game
  oracle damage selection about **1.1–1.2s**. These oracle costs do not extrapolate
  to a full 5v5 tree.
- Exact whole-game scoring takes about **0.12–0.16s** per policy.
- Both probe anchors' constructed attackers independently reproduce exact best
  response values. The failed bound and its mathematical correction are recorded
  above; no completed selection score was changed by that fix.
- GPU/CPU checks cover legal response values, read-only selection, ordinary reach
  agreement, actual expansion costs, retained regrets, forced-CALL exposure,
  historical completion, save/reload and eager/CUDA parity.
- VM 61054688 has approximately **37 GiB free** after the study. Only compact
  result files were downloaded; all new solver checkpoints remain on the VM.
  No artifacts were deleted and no rental was stopped or destroyed.

Remote root: `/root/liars_poker/artifacts/pbs18_selection_20261125/`.
Substudies: `main_v2`, `sweep4`, `sweep64`, `middle16`, `exposure16`, `history16`,
`explore16`, `explore64`, `mix4`, `mix_history16`, `probes_reach`, `probes_damage`.
Each selection folder retains the growth schedule and warm-512, warm-2048 and
cold checkpoints, with results/status files. Probes retain their complete
shortlists and per-case results.

Local evidence: [all results](../../data/pbs18_selection_complete_20261125.json),
[summary](../../data/pbs18_selection_summary_20261125.json),
[analysis/controls plot](../../../scripts/analyze_pbs18_selection.py),
[budget/probe plots](../../../scripts/plot_pbs18_selection.py),
[probe runner](../../../scripts/probe_pbs18_expansions.py).

## Recommended next direction

Keep retained regrets and a fresh published average, but maintain a separate
coverage-preserving selection policy. Historical reach and short preliminary
solves are concrete candidates. Add a value-aware vulnerability signal where
it is cheap enough; validate actual expansion gains instead of assuming more
accurate attackers or fixed mixtures always choose better branches. The next
larger-game comparison should test these mechanisms at modest edge budgets,
with the production completion, before paying for another million-edge opening.
