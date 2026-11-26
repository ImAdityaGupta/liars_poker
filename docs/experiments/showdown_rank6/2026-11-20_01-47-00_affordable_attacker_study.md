# Affordable attackers for search policies

## Aim and authorization

The user authorized approximately two hours of autonomous work to pause the
expensive own-D1 evaluation and establish a more useful evaluation method.
Worker 82989 on VM 61054688 was suspended with SIGSTOP at 01:48 UTC. Its live
trajectory and caches remain intact; all three opening banks had already been
losslessly archived and checksum verified. No artifacts are deleted.

## Main findings

The original evaluation is preserved and paused. A much cheaper, legal attacker
now exposes a large weakness in GSG and HALF0. **A011 remains inconclusive.**
The cheap attacker is not accurate enough to call these scores full own-D1 or
use them as a universally calibrated ranking.

![Independent scoring and evaluation cost](../../figures/pbs_affordable_attacker_20261120.png)

| Defender | P1 wins against cheap attacker, 32 trajectories [95% CI] | P2 wins against exact optimized opening then CALL | Combined restricted-attack gap [95% CI] | New P1 scoring time |
|---|---:|---:|---:|---:|
| GSG | 22.363% [14.432,30.294] | 48.3724% | 29.264% [21.333,37.196] | 17.47 min |
| HALF0 | 28.888% [20.934,36.842] | 48.2350% | 22.877% [14.923,30.831] | 3.31 min |
| A011 | 50.014% [43.772,56.256] | 47.9404% | 2.046% [-4.197,8.288] | 3.40 min |

P1 uses the fixed-coefficient reply and opening controls. Without the additional
opening control, the means are 20.858%, 28.508%, and 49.933% respectively; the
conclusion is the same. The P2 column is an exact restricted attack, not D1.
Their sum gives a legal-attack exploitability **lower-bound diagnostic**, with
sampling error on P1. It cannot certify an upper bound on exploitability.
The small negative lower CI for A011 reflects an inconclusive estimate.

For context, independently recalculated **full direct-D1** on hybrid152k gives
a gap of **4.916% [4.614,5.217]**, using 65,536 games per seat in 53 seconds.
The same cheap HALF0 model does *not* reproduce that hybrid score, so the rows
above are not a like-for-like full-D1 ranking against hybrid.

These are the published policies at their canonical budgets: A011 uses
4,096 opening / 2,048 middle / 512 late search updates; GSG and HALF0 use 512.
They are not equal-compute ablations. Differences cannot be attributed solely
to neural values, depth, or compression.

### Follow-up: target-specific refinement and handoff beliefs

The **32 completed independent A011 scores** against target-specific, four-belief
refinement give **46.160% [42.249,50.072]** P1 wins. With the same restricted
P2 attack, the gap diagnostic is **5.899% [1.988,9.810]**. This still does not
settle whether its true gap, or its full-D1 gap, is below 5%.

The two independent 16-trajectory cohorts gave 47.016% and 45.304%. They took
**34.36 minutes combined**, of which **31.06 minutes** were target queries at
24 distinct first-handoff decisions. Unchanged defender scoring and other work
took the remaining **3.30 minutes**. This identifies the remaining cost much
more narrowly than saying that every whole game requires a fresh expensive
D1 solver.

![A011 confirmation and GSG handoff diagnosis](../../figures/pbs_affordable_followup_20261120.png)

## Why this study

The current GSG attacker enumerates candidate raises and reconstructs the
defender under eight possible hidden search histories. New histories often
require full grown-tree solves. The evaluator produced only four extra scores
in approximately six hours. Better local kernels alone did not fix this cost.

At the review, HALF0's measured gap was 29.8% [17.6,42.0], GSG's 13.0%
[2.2,23.8], and A011 remained inconclusive. These are approximate own-D1 scores,
with sampling intervals excluding attacker approximation error.

## First candidate: exact opening, hybrid continuation in the attacker model

For constructing the attacker only, model the target by its saved opening
realization moments, followed by hybrid152k at the opening's actual tree
boundary. Preserve all grown opening branches when available. Integrate hidden
opening iterates correctly through own-realization weights; do not average
action probabilities pointwise or expose a scoring draw to the attacker.

The attacker is ordinary pure receding D1 against this inexpensive model:
CALL is exact; every legal raise integrates the modeled reply then CALL.
The actual defender is unchanged during independent whole-game confirmation.
No new network training is required. This is a new approximate attacker, not
the original own-D1 score or a certified exploitability upper bound.

## Validation and decision gates

1. Check the realization-to-behavior conversion, posterior propagation and
   hand-dependent pure decisions using independent small enumeration.
2. For hybrid as the target, this reduces to its actual D1. Compare action
   values with the existing tensor evaluator, then obtain a precise hybrid
   calibration score on GPU.
3. Compare proposed decisions against saved full-D1 Q tables on HALF0, GSG and
   A011. Report hand-weighted action-value loss, not just agreement percentage.
4. Score promising attackers against unchanged search defenders with independent
   hidden draws and existing hand integration / action control variates.
5. If the cheap continuation loses too much attack quality, use the cached
   full-D1 values to identify useful targeted refinements or reject this model.

Reuse pre-generated independent scoring prefixes only after proving that the
new attacker's earlier actions match the original ones. A prefix generated under
a different attacker is not a valid new whole-game sample.

## Running log

### 01:48 UTC — pause and implementation

Verified the original worker and preservation receipts before pausing. There
are approximately 19 GiB free on disk. New code and results use separate files;
the frozen production evaluator and its source identities are unchanged.

Further results, failures and choices are appended below.

### 01:59 UTC - calibration and an informative rejection

The independent enumeration tests passed, including irregular grown blocks and
private-iterate realization weighting. The new D1 values also agree with the
existing GPU tensor D1 evaluator (tolerance 2e-6).

Hybrid152k calibration: **65,536 independent trajectories per seat in 53.0s**,
after a short batch sweep. Defender P1 wins **46.470% [46.252,46.687]**; defender
P2 wins **48.615% [48.406,48.823]**. Combined direct-D1 gap is
**4.916% [4.614,5.217]**. This recovers the expected approximately 5% gap.
The batch sweep took 7.04/5.04/3.29s for 4,096 games per seat at batch sizes
256/1,024/4,096 respectively, with matching scores.

The saved expensive query tables make the cheap surrogate's weakness clear:

| Target as P1 | Cached decisions at public ply 3 | Mean loss in D1 action value | Agreement within 1e-6 |
|---|---:|---:|---:|
| HALF0 | 11 | 28.815 pp | 12.05% |
| GSG | 7 | 22.396 pp | 14.15% |
| A011 | 8 | 11.293 pp | 26.18% |

These average over saved public histories, weighting attacker hands by chance
compatibility and the original defender's own reach. They are **local D1 value
losses, not whole-game win-rate losses**. Opening-only choices agree exactly.
Beyond the opening, both policy and posterior errors become possible.

This rejects the idea that replacing later target play with hybrid is by itself
a faithful cheap D1 model. All cached queries took under a few seconds per target
after loading the verified opening mean (4-8s); speed is excellent but fidelity
is not. Raw evidence: `artifacts/pbs_surrogate_20261120/cached_query_audit.json`.

### 02:03 UTC - salvage the expensive construction, score independently

Next test: freeze all already-computed full-D1 decisions, with the explicit cheap
surrogate only for unknown histories. This is a valid pure attacker and requires
no expensive counterfactual solves during scoring. It does not erase the historical
cost of constructing those decisions. Its quality away from cached histories is
an empirical question; cache coverage is logged.

Confirmation uses previously untouched independent scoring indices 32-47 in
each seat. Every earlier attacker decision is checked for equality across **all
246 hands** before any prefix is reused. The original defender, its independent
private draw, internal belief updates, search budgets and whole-block commitment
remain unchanged. Primary estimator: joint-hand integration plus the one-reply
action control variate, coefficient fixed at 1. Original cache databases are
read-only and their decision content is fingerprinted before/after confirmation.

### 02:09 UTC - frozen cache coverage is insufficient

All 96 planned confirmation trajectories finished (16 per seat per target),
with prefix reuse gates passed. GSG suffix scoring took 349s; A011 21s; HALF0
21s, excluding opening loads and checks. None of the new post-prefix decisions
hit a saved expensive decision. Thus this arm mainly tested the cheap fallback,
not a strong cached attacker. It is rejected as the main evaluation method.

| Defender | P1 wins [95% CI] | P2 wins [95% CI] |
|---|---:|---:|
| HALF0 | 40.34% [30.67,50.01] | 48.90% [48.57,49.22] |
| GSG | 51.31% [41.71,60.90] | 48.62% [47.92,49.32] |
| A011 | 53.87% [43.57,64.18] | 49.13% [47.65,50.61] |

These numbers **do not establish low exploitability**. They demonstrate that
we can score unchanged defenders much faster once attacker construction becomes
cheap, while also showing why a poor model of the defender is not sufficient.

The query audit was also refined to condition on the attacker's own earlier
pure actions. Only about 7-10 attacker hands remain reachable at these ply-3
histories. On this more relevant weighting, hybrid-model losses remain large:
30.59pp HALF0, 24.95pp GSG, 12.58pp A011. Even selecting the best true-Q action
among the hybrid model's top eight leaves average losses of 8.44/5.51/4.63pp.
Those shortlists require about 13-16 distinct action queries per history after
unioning across reachable hands. Simple hybrid shortlisting is not enough.

### 02:18 UTC - short local solves look more faithful

Pilot on one previously saved history per target. The cheap model performs a
two-ply HALF0 solve, even when the actual target is GSG or learned A011. Three
belief approximations are compared: all eight saved construction particles;
their mean internal beliefs; and final opening realization marginals, requiring
no stored hidden particle states. These change only the attacker's model.

First results, using the final-opening approximation and 16 local updates:
HALF0 history `[2,9,10]` has **0.403pp** average action-value loss; GSG history
`[1,16,23]` has **0.131pp**. These pilot averages use defender-reach weighting
over all attacker hands; the broader follow-up also conditions on the
attacker's own earlier actions. They are not whole-game strength estimates.

I implemented a padded two-ply engine that batches different latest claims.
Each row retains its own legal root actions and exact CALL matrix. Independent
float64 comparisons against separate unpadded solves passed. This allows all
candidate replies in a small claim band to share one GPU solve and CUDA graph.
It is an attacker-model accelerator; the frozen defender solver is unchanged.
A broader 16-update audit is queued across all saved query histories.

### 02:39 UTC - broader audit and independent scoring

The padded engine passes float64 parity against separate unpadded solves,
including reuse with different legal actions. The wider audit gives:

| Target as P1 | Short model, 16 updates | Short model, 64 updates | Best true-Q action among the 64-update model's top four |
|---|---:|---:|---:|
| HALF0 | 6.740 pp | 4.113 pp | 0.147 pp |
| GSG | 3.505 pp | 3.774 pp | 0.000 pp |
| A011 | 9.559 pp | 3.995 pp | 0.501 pp |

These are local action-value losses against the saved expensive D1 query,
conditioned on the attacker's reachable hands. The last column is an **oracle
shortlist diagnostic**, not an implemented attacker. Unioning the four candidates
across reachable hands requires about 9-11 distinct candidate replies per
history. This is substantially better than the hybrid-only proposal.

Fresh scoring indices 48-63, with the defender's actual policy unchanged:

| Defender as P1 | Wins [95% CI], reply control | Wins [95% CI], additional opening control | Scoring + attacker construction |
|---|---:|---:|---:|
| GSG | 23.69% [10.93,36.46] | 21.82% [9.76,33.88] | 483 s |
| A011 | 53.02% [43.88,62.16] | 53.86% [42.56,65.15] | 99 s |
| HALF0 | 34.27% [23.52,45.01] | 32.76% [22.93,42.58] | 90 s |

All three rows have only 16 public trajectories. The GSG weakness is large,
but another cohort is planned before drawing a strong conclusion. A011 is
unresolved. These are valid pure-attacker scores, **not exact D1 estimates**.
The attacker uses a short two-ply HALF0 model at the first uncertain reply and
hybrid afterwards. The defender still uses its full canonical solver, private
iterate, beliefs, and block commitment.

The opening control uses an exactly integrated stop-at-CALL reference for the
same random prefix. Its expectation is calculated from saved opening realization
moments. Adding `E[reference] - sampled_reference` is unbiased, with coefficient
fixed at 1. It is separate from the existing reply-action control. The improvement
in variance is not guaranteed; both estimates are retained. Confidence intervals
describe sampling error, not modelling error in attacker construction.

### 02:44 UTC - calibration rejects a universal ranking claim

Applied the **same approximate HALF0 reply model** to hybrid152k. At the first
32 completed trajectories, hybrid wins 69.78% [62.50,77.05] with the reply control.
This is dramatically weaker than its actual D1 attack (46.47% above). The cheap
model is target dependent: it can expose a genuine GSG weakness while still
being unsuitable for comparing all policies with one calibrated strength scale.

The calibration was stopped after its saved batch; no need to spend the full
256-trajectory budget establishing this failure. Original evaluation remains
paused. Next: refine only the proposed candidates using short **target-specific**
solves, audit against saved expensive Q values, and repeat the independent
GSG/HALF0/A011 scoring cohort. The dashboard at localhost:18810 now separates
this screening protocol from the preserved original own-D1 results.

### 02:56 UTC - replication and what changes in play

The second independent GSG cohort gives 22.91% [12.21,33.61] P1 wins with the
opening control, close to the first cohort's 21.82%. Combined results are above.
There is enough evidence to reject the idea that GSG is merely a slightly
exploitable policy whose weakness we cannot afford to detect. This does **not**
establish its precise full-D1 gap.

On the paired indices 32-47, changing only the approximate attacker's later
model reduces GSG's P1 score by **33.28 pp [19.84,46.73]**. Its fourth action
changes on 12/16 paths. For HALF0 the reduction is 17.59 pp [6.55,28.63], with
11 changed paths; A011's reduction is 7.03 pp [0.40,13.65], with 9 changed paths.
These paired intervals use the reply control; the opening correction cancels.

GSG's 32 new games terminate after 3/5/6 plies on 7/6/19 paths respectively.
Thus the new attack is mostly targeting the first handoff and calling the
resulting response. Example public action IDs (one-based claims, 0 = CALL):
`[2,13,17]` followed by the old model's `50` becomes `33`, then GSG raises to
`62` and is called. Another is `[1,12,16]`, then `22`, GSG raises to `32`, CALL.
These are illustrative paths, not conditional win-rate estimates.

### 02:59 UTC - exact attack within all known opening branches

Implemented a backward pass over the entire saved opening topology, including
GSG's grown branches. The attacker may CALL, or raise to a defender decision
whose strategy is already stored. It never enters an unknown defender
continuation; it CALLs at its own frontier. Private iterations are integrated
through own-realization moments, with maxima taken per attacker information
set rather than per hidden deal.

Independent hidden-draw/hand enumeration passed for both seats, uniform and
grown trees, and 69-claim histories. The first full-size prototype stopped on a
NumPy shift overflow above claim 63; this was fixed with Python integer shifts
and covered by the 69-claim test. No score was emitted by that failed attempt.

| Defender | P1 wins, exact restricted attack | P2 wins, exact restricted attack | Backward-pass time, both seats |
|---|---:|---:|---:|
| A011 | 50.2152% | 47.9404% | 11.13 s CPU |
| GSG | 50.9531% | 48.3712% | 19.40 s CPU |

Loading and building the topology take extra time. This score is cheap and
deterministic, but the restriction avoids the important GSG weakness: its poor
response after leaving the saved opening. The very small improvement from using
GSG's extra known branches does not make this an adequate main diagnostic.

### 03:05 UTC - restoring carried beliefs without restoring huge banks

The worst cached A011 decision loses 10.287 pp of local D1 action value under
the short HALF0 model. Refining shortlisted actions with A011 itself gives
7.789 pp at 64 updates, 6.463 pp at 256, and **8.649 pp at the canonical budget**
when using final-opening marginals as its internal beliefs. More iterations
alone do not fix the approximation. GSG's analogous full-four-ply, no-growth
query also retains an 8.631 pp loss; its topology remains approximate.

For HALF0's worst cached decision, target-specific 256 updates reduce the loss
from 16.475 pp to 0.0149 pp. Restoring all eight carried construction beliefs at
the canonical budget reduces it to zero on this diagnostic. That full eight-
belief query costs 114 seconds for six candidate replies, versus 15 seconds
with one approximate belief.

To investigate A011 properly, a streaming reader extracts only needed rows from
the verified compressed opening banks. In 51.45 seconds it recovered the eight
construction states for 1,700 possible reply roots from 41 public histories,
writing 62.67 MiB. All 4,032 overlapping saved-input comparisons have **zero
numerical difference**. Full decompressed SHA256 checks pass; scoring private
draws are never used. A 2/4/8-particle shortlist audit is now running.

### 03:12 UTC - target-specific query audit

On the worst A011 cached history, restoring two/four/eight construction beliefs
and using the canonical target query budget reduces local value loss to
0.859/1.038/0.644 pp, costing 34/66/129 seconds for nine candidate replies.
With eight beliefs, the candidate Q values match the saved expensive evaluator
to **3.06e-8**. The remaining 0.644 pp loss is from the candidate shortlist.
This is direct evidence that carried-belief approximation was a major error
source; it is not evidence that all eight particles approximate the infinite
hidden-history mixture perfectly.

The next two difficult cached histories have four-particle losses of 0 and
0.102 pp (75 and 104 seconds). All three were selected for large coarse-model
error, so this is a diagnostic stress set, not an unbiased average-quality
sample. The original full D1 caches are unchanged.

A 16-trajectory independent whole-game confirmation is running for A011 with
this four-particle, target-specific refinement. Only the proposed actions at
P2's second decision are refined; later attacker decisions use the cheap model.
The actual A011 defender still uses its canonical search, independent private
draws, and full block commitment. The dashboard shows this as a separate row.

Two bounded follow-ups are queued: measure actual versus internally assumed
hand mass at GSG's observed first handoffs; and test batching of target-specific
**attacker-model** queries. The latter is allowed to be an approximation and
will be checked against saved Q values. It must not change the frozen defender
or reinstate the previously rejected batched A011 deployment policy.

### 03:31 UTC - GSG handoff audit: a concrete failure mode

Replayed the first handoff on all 25 qualifying paths from the 32 independently
scored GSG games. The new attacker's fourth action exactly matches the recorded
action after restoring the saved RNG. The defender's internal beliefs are
updated with its stored belief strategy, exactly as in the actual scorer; the
actual conditional joint hand distribution is updated with the attacker's pure
action. These two distributions are deliberately kept separate.

Across those paths:

- The mean actual probability of winning by immediately calling is **97.08%**.
  The same call, evaluated under GSG's internal opponent beliefs and weighted
  over the actually present own hands, is worth **30.30%** on average.
- The mean per-own-hand absolute call-value discrepancy is **68.51 pp**.
- GSG raises on **21 of the 25** paths. This is descriptive evidence about these
  attacked paths, not the score of a newly evaluated always-call replacement.
- Two paths lose substantial actual conditional mass to compression: **58.27%**
  at index 54, and **100%** at index 42. The internal discarded-mass estimates
  were below **0.01%** in both cases. The other 23 paths discard less than 0.1%
  of actual mass, yet still show large call-value discrepancies.
  Both large losses come from excluded **opponent** hands; actual own-hand mass
  remains covered. Index 42 retained 90 own and 69 opponent hand types.

One illustrative history is `[6,12,19,22]` (one-based claim IDs): GSG estimates
calling at about **20.41%**, while the attacker-conditioned call win chance is
**100%**. GSG raises to `31`, and the attacker calls. This is also the path with
100% of actual conditional joint mass outside the compressed rectangle.

This does **not** mean that a defender should be given the attacker's true
range. That would change the information available to it. Nor is a belief
mismatch alone a programming bug: an adversary can deviate from the strategy
used to form beliefs. It means our current continuation construction is not
robust to those deviations. Extra depth within the wrong assumed continuation
problem is not guaranteed to repair that.

The evidence also limits the interpretation of compression. It is efficient
under its stated internal-PBS mass bound, but that bound is not an adversarial
guarantee. Removing compression alone would not remove the large range mismatch
on the other 23 paths. A causal comparison with compression disabled remains
future work; this audit did not silently change the deployed GSG policy.

## What these findings change

1. **Evaluation is tractable enough to reject weak candidates.** A cheap pure
   attacker can expose GSG/HALF0's large vulnerabilities in minutes. We should
   use that screen before paying for a precise expensive own-D1 estimate.
2. **Competitive candidates need target-specific confirmation.** The same cheap
   HALF0 model fails badly against hybrid152k. For A011, preserve the carried
   construction beliefs, shortlist with cheap search, and refine against its
   actual continuation model. Audit candidate Q values against saved full-D1
   queries, then score on independent games. Do not call a weak-model ranking
   a universal exploitability scale.
3. **Prioritize the first continuation handoff over another depth-only run.**
   Compare a few frozen attacked roots with and without compression, and with
   a more robust continuation/guard. Keep the defender's available information
   fixed. The actual attacker-conditioned ranges are diagnostic oracles only.
4. **Keep learning experiments downstream of this check.** Better leaf fits
   could help, but the current results do not isolate a network-capacity problem.
   HALF0 also fails, and correctly carrying hidden search beliefs matters even
   when querying the same frozen neural policy at its canonical update budget.

The main remaining measurement for A011 is a narrower independent score under
the refined attacker, followed by a stronger second-seat attack if its first
seat remains competitive. A low restricted-attack score can never certify a low
true exploitability upper bound. A large score can already disqualify a policy.

### 03:34 UTC - attacker-only batching screen

On the most difficult saved A011 query, using all eight construction beliefs:

| Query batch | Time for nine shortlisted raises | Reach-weighted lost D1 action value | Maximum candidate-Q difference from original full-D1 query |
|---|---:|---:|---:|
| 1, canonical reference | 129.08 s | 0.644 pp | 3.06e-8 |
| 2 | 73.15 s | 0.797 pp | 0.02913 |
| 4 | 45.46 s | 0.848 pp | 0.03475 |
| 8 | 30.66 s | 0.797 pp | 0.02743 |

Batch 8 is **4.21x faster** here. This is not a numerical-equivalence result:
learned search amplifies the changed batched reductions. It is acceptable as an
explicit approximate attacker candidate, but it must not replace the frozen
defender's deployed solver. Two more cached difficult positions are queued for
the same quality-versus-time check. The ongoing independent game replication
retains batch 1 and four beliefs, so its attacker is unchanged between cohorts.

### Next bounded checks, before another learning campaign

- Finish A011's independent confirmation and its batching audit. If promising,
  validate the faster attacker on fresh games before using it as a main score.
  Preserve the exact hybrid D1 reference as a calibration control; substituting
  a HALF0 model for hybrid is already known to fail.
- At a few *fixed* observed GSG handoffs, compare the same search and beliefs
  with compression enabled/disabled. Separately test a root whose opponent
  support is protected against the known attacker alternatives. This isolates
  compression from unsafe continuation assumptions without rerunning openings.
  Keeping all opponent hands while compressing the own-hand dimension is a
  useful intermediate control. At index 42, its payoff matrix would be
  `90 x 246` rather than `90 x 69`, still smaller than full `246 x 246`.
  These are matrix sizes, not measured runtime predictions or safety guarantees.
- Use the actual conditional range only as a clearly labelled oracle diagnostic
  for these fixed decision problems. A policy deployed against an unknown
  opponent cannot be handed that range. A practical repair must use information
  available to the policy: stronger continuation values, explicit opponent
  alternatives, or defensible root constraints.
- Measure whole-game changes against the frozen cheap attack *and a fresh
  refined attack*. A patch that only defeats the frozen attack can overfit it.

No new learning campaign or modified GSG policy was launched in this study.

### 03:53 UTC - independent A011 confirmation complete

| Cohort | P1 wins with reply + opening controls [95% CI] | Trajectories | Time |
|---|---:|---:|---:|
| First, indices 48-63 | 47.016% [42.198,51.835] | 16 | 14.95 min |
| Independent repeat, indices 16-31 | 45.304% [39.009,51.600] | 16 | 19.41 min |
| Combined | **46.160% [42.249,50.072]** | **32** | **34.36 min** |

The combined unadjusted hand-integrated score is 39.376% [29.028,49.724]. The
fixed-coefficient controls reduce variance by approximately **7x** relative to
that already hand-integrated score. Raw, reply-only and combined-control results
are all retained; the raw and adjusted small-cohort point estimates can differ.

As a separate precision check, fit the two control coefficients using the
*different* short64 attacker's indices 32-47. These seeds do not overlap either
refined confirmation cohort. Ridge-regularized coefficients are 0.967 and 0.911,
close to the existing 1 and 1. They produce 45.875% [41.975,49.776], with only a
0.5% variance reduction over the primary estimator. **Keep the simpler existing
coefficients.** This check does not justify replacing the primary score.

One useful future estimator improvement is to retain the per-hand target reply
probabilities already computed during refinement, then reuse them only in the
scoring baseline. Currently the reply control still uses the cheaper model.
This could improve its accuracy without additional target solves, but requires
a separate zero-mean/control test and independent variance comparison. It must
not accidentally change the attacker's decision cache or expose scoring
private information to construction. This was identified, not implemented.

### 03:55 UTC - final budget check and decision

All cases below use eight correctly carried construction beliefs and batch 8.
Loss is the reachable-hand-weighted shortfall from the best saved full-D1
action value; timing covers all shortlisted raises at that public history.

| Cached difficult position | 64 updates: loss / time | 256 updates: loss / time | Canonical budget: loss / time |
|---|---:|---:|---:|
| `536872192` | 7.940 pp / 4.39 s | 2.559 pp / 7.87 s | **0.797 pp / 30.66 s** |
| `35652096` | 20.452 pp / 5.40 s | 4.174 pp / 11.53 s | **0 pp / 33.37 s** |
| `2147615744` | 0.239 pp / 8.43 s | 0 pp / 18.18 s | **0 pp / 36.12 s** |

Reducing updates is not reliable enough for the proposed confirmation attacker.
The next candidate should keep canonical budgets, preserve all eight carried
beliefs, and batch them. The batch-8 quality audit passes these three difficult
positions, but **independent whole-game validation of that faster attacker is
still required**. Today's 32-game confirmation used four beliefs and batch 1;
do not silently merge the two protocols.

The finite queue finished at **03:55 UTC**, and final publication at 03:56.
The original expensive own-D1 worker is still paused with its in-flight state
retained. No further GPU job or learning resume is queued. The dashboard stays
available for review. The study ran slightly beyond two hours to finish the
independent confirmation and its bounded timing checks.

## Artifacts and reproducibility

The **736,429-byte (0.70 MiB)** evidence archive has been downloaded to
`artifacts/study_archives/affordable_attacker_20261120.tar.gz` on the laptop.
Its SHA256 matches the VM receipt, and every archived member was checked on
the VM before transfer. The final JSON and both figures are also in `docs`.
Twelve focused correctness tests passed during the study; the final dashboard
passed its live rendering/missing-data/zoom check. Source query caches stayed
unchanged, and worker82989 was verified stopped. There are about18GiB free on
the VM. The GPU is idle after the finite study; the instance remains rented.

- VM study directory: `/root/liars_poker/artifacts/pbs_surrogate_20261120`.
  `confirm/<method>/<policy>/records` contains each complete score, controls,
  public actions, timing, and refinement metadata. Prefix gates and frozen
  source-decision fingerprints are retained in the manifests.
- `hybrid_q_parity.json` and `hybrid_calibration.json` record the hybrid control.
  `short_model_T64_audit.json`,
  `particle_refinement.json`, and `query_batch_screen.json` retain query audits.
- `handoff_failure_audit.json` retains all 25 conditional-path diagnostics.
  `study_summary.json` and `followup_summary.json` summarize the two scoring
  protocols separately. The graph axes show fixed-policy scoring precision,
  not policy learning progress.
- The sparse A011 construction-belief file is 62.67 MiB. Its extraction gate
  compares 4,032 rows bit-for-bit with the original inputs; source banks are
  SHA256 verified. The file is a cache for the tested public histories, not a
  replacement for the original complete opening banks.
- Dashboard: `http://localhost:18810`. Its update does not resume the old
  evaluation. `publish_pbs_affordable.py --dashboard` refreshes this dashboard
  alone. `--complete` refuses to mark the study done while finite workers run.
- A small evidence archive is prepared by `archive_pbs_affordable_study.py`.
  It includes results, logs, scripts, tests and figures, excludes large tensor
  states/opening banks, and verifies every included file after compression.
  **This is not a complete backup permitting the VM to be wiped.** All original
  artifacts remain in place; no deletion or instance shutdown is authorized.

The original expensive worker remains SIGSTOP-suspended at PID 82989. Its
opening preservation manifest is
`artifacts/pbs_own_d1_20261119/preserved_openings/manifest.json`. Resume requires
an explicit scheduling decision; the finite study never automatically resumes
that worker or learning.
