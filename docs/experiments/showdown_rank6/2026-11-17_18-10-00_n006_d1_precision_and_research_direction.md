# N006 precision evaluation and the next research direction

17 November 2026. The user authorized more N006 D1 scoring after the immediate
fit-14 versus hybrid152k evaluation, aiming for about **±1 percentage point**
on the mean of the two seat win rates. The interval measures scoring noise,
conditional on the fixed approximate attacker; it excludes missed exploits.

## Queue and reproducibility

1. Finish the already-running fit-14 evaluation and checkpoint-pause learning.
2. Validate the new scoring/cache/streaming paths on CPU and CUDA.
3. Build and persist the exact opening mean and eight construction draws.
4. Stream independent scoring draws through the opening once. Save only
   visited prefixes, their RNG state, joint hand weights, internal beliefs
   and the final opening decision row. Do not save a full opening per game.
5. Run an independent variance pilot: 20 P1 and 64 P2 trajectories. Compare
   hybrid rollout controls with a cheap one-reply-then-CALL control using both
   hands. The latter reuses D1's already-computed response probabilities.
6. Freeze control coefficients and confirmation sample counts from the pilot.
   Give the seats separate budgets; finish cheap P2 work independently.
7. Score the fixed confirmation sample, then resume the unchanged learner.

Artifacts: `artifacts/pbs_n006_precision_20261117`. Runner:
`scripts/run_pbs_d1_precision.py`; scoring/cache code:
`scripts/pbs_d1_precision.py`. Dashboard: localhost18810.

The prior eleven-per-seat pilot is retained as historical evidence. Its
attacker query caches are copied and reused with exact fingerprint checks;
its scores are not mixed into the new confirmation sample. The attacker still
uses eight possible earlier private-draw histories and all 512 current-block
iterations. Neither actual scoring draws nor scoring hand posteriors enter
attacker action selection. Whole four-ply opening blocks are retained.

## Precision and cost

The old P1 controlled trajectory variance was about0.075, versus0.00114 for
P2. A combined ±1pp interval could therefore need roughly750–1,000 P1 samples
with the old estimator. At the pilot's7.4minutes per P1 trajectory, simply
repeating that implementation would be very costly. Cached decisions may
improve throughput, but the short pilot does not measure that scaling.

The new independent pilot selects among raw scoring, unit hybrid control,
unit reply control and a regularized two-control fit. Leave-one-out pilot
errors screen the fitted coefficients. Confirmation samples are independent.
Allocation includes a50% planning-variance cushion, minimum64 P1/1,024 P2,
and a2,048-per-seat cap. The cap is explicit: the actual final CI is reported,
and reaching the cap is not represented as achieving the precision target.
Interim intervals are descriptive, not repeated fixed-confidence claims.

The reusable eight-draw opening bank is about16GiB rather than the original
76GiB bank that also retained32 full scoring draws. Prefixes take much less
space than full trees. Checksums protect saved opening arrays. Each scored
trajectory and its prefix are saved independently; interrupted campaigns can
resume without discarding completed samples. The original source policies,
checkpoints and pilot caches remain unchanged.

## Validation

Local tests passed for opening-bank roundtrip/checksums, unchanged attacker
choices, streamed-prefix/resumed scoring versus the original scorer, exact
zero expected action-control correction, and separate-seat variance formulas.
All **18 CPU/CUDA checks passed** on the replacement 5090. The coordinator
started at18:20 UTC, after fit14 finished and the learner checkpoint-paused.
At18:29 the opening solve had reached128/512 updates. The production worker is
running; a precision result has not yet been produced.

The preceding fit14 evaluation took36.7minutes and scored:

| Seat / aggregate | Win rate versus hybrid152k, 95% sampling CI |
|---|---:|
| P1 | 51.250% [50.197, 52.303] |
| P2 | 49.548% [49.050, 50.045] |
| Equal-weight mean of seats | **50.399% [49.817, 50.981]** |

This is64 independent public trajectories per seat, integrating compatible
hands with rollout controls. It does not establish improvement over N006.
N006 remains the frozen target of the new D1 campaign; fit14 is not substituted.

The requested precision is interpreted as a **95% half-width of1pp for mean
win rate**, not a1pp total interval width. If reporting the derived gap
`1 - (P1 win + P2 win)`, that transformation doubles the mean's half-width.
Scoring more games does not strengthen the eight-particle attacker or quantify
the error from exploits it misses.

## Research synthesis

### What the limited D1 evidence actually establishes

Fixed-opponent matches can hide an improvement in resistance to exploitation.
The absence of a convincing hybrid152k win-rate trend is therefore not proof
that learning has stalled in that sense. Our current5v5 D1 evidence is:

| Defender | Independent public trajectories per seat | P1 win rate against its attacker | P2 win rate against its attacker |
|---|---:|---:|---:|
| Earlier average-exact half-mixture search, no learned correction | 8 | 33.62% [21.43,45.81] | 48.76% [46.27,51.24] |
| N006, learned current-belief half correction | 11; pilot stopped at time budget | 35.39%; standard error8.26pp | 49.29%; standard error1.02pp |

The first row's published intervals are small-sample normal approximations.
No fixed-N interval was reported for the incomplete second pilot. These are
controlled scores; N006's raw P1/P2 estimates were38.86%/57.07%. Different
control corrections on these tiny samples are expected; they are not different
played policies.

The repeated asymmetry is a warning about P1 vulnerability that the roughly50%
fixed-hybrid matches do not reveal. Its magnitude is not established. P2's
near49% result only means this approximate attacker has not shown a large
weakness in that small sample. It does not certify low exploitability.

Do not interpret33.62% ->35.39% as measured learning progress: the older target
uses a different half-mixture backup, and its attacker had four past-state
particles rather than eight. No matched successive-network D1 curve exists.
A011 and B005 also have no completed comparable block-aware D1 result here.
The new N006 campaign is intended to establish one useful anchor, not by itself
a trend across training. Sources: [earlier half-mixture D1 pilot](2026-11-16_04-50-00_5v5_current_half_correction_overnight.md#completed-pilot-and-verified-launch-0550-utc)
and [N006 pilot](2026-11-16_21-50-00_5v5_n006_hidden_iteration_d1.md#results).

### What the sequence of projects actually taught us

| Stage | Durable contribution | Limitation that remains |
|---|---|---|
| O4 and the original neural CFR+ work | Learning the accumulated average policy properly was crucial. Weak average fitting could hide much better underlying regret updates. Unit regret weights and aggregate-before-clip updates also mattered. | A low-quality published policy need not imply a bad game-solving algorithm; the representation and fitting path can be the bottleneck. |
| Early tabular / later neural hybrids | Store exact regret and average-policy information where compression was costly, retain neural coverage later, and train the whole changing strategy together. This remains a strong practical method with cheap deployment. | Fixed early tables do not adapt to a better suffix. Fully trainable hybrids avoid that particular restriction, but later neural regret/value errors and sampling remain. |
| M/Q/R and mu/rho continuation loops | Early decisions can improve substantially using frozen continuation policies, explicit opponent menus and tabular solves. Continuation tables also enabled stronger optimized-start attacks. | Huge columns, frozen suffixes and a finite menu limit scaling. Better solutions to a noisy or restricted continuation game need not improve true exploitability. |
| ReBeL-like PBS search | Cheap deterministic leaves plus local search can already be competitive with a long-trained hybrid. Belief-conditioned residual learning is a plausible way to improve those leaves. | Repeated rounds do not yet give a convincing strength-versus-compute curve. Local convergence, horizon error, target bias, generalization and policy assembly must be separated. |

Historical evidence: [project review through the O4/neural phase](../../explainers/project_review_since_september_2026.md),
[early hybrid results](../69_claim/2026-10-26_13-49-32_69_claim_hybrid_overnight_results.md),
[mu11/M10 matched review](../69_claim/2026-10-27_04-38-24_69_claim_mu11_m10_matched_final_review.md),
[rho high-precision results](../69_claim/2026-10-28_20-56-38_69_claim_rho_tensor_precision.md).

I would not call the continuation work a failure. In the4v4 game, mu11's
optimized-start score was48.9804% versus M10's48.8243% in the matched review,
and rho07's longer solve improved its optimized-start score by about0.348pp.
These were useful gains and useful evaluators. They do not establish that
building full continuation columns is our best scalable training engine.
Likewise, we do not have a completely matched compute/attacker comparison
proving hybrids dominate every continuation policy. Distinguish4v4 from5v5:
both have69 claims, but their private-hand spaces differ.

### What the current results say

The [completed frozen matrix](2026-11-16_20-45-00_5v5_baseline_neural_matrix_extension.md)
gives these equal-seat averages:

| Policy | Versus hybrid152k | Versus A011 |
|---|---:|---:|
| CALL4 | 49.569% [49.217, 49.921] | 48.667% [48.156, 49.179] |
| HALF0 | 50.531% [50.075, 50.987] | 49.629% [48.952, 50.306] |
| N006 | 50.135% [49.800, 50.470] | 49.598% [49.161, 50.036] |

N006 versus HALF0 was49.498% [48.801,50.196]. These intervals do not establish
that the current learned correction is better than HALF0. They also do not
prove equivalence, and CALL4 has a different depth schedule. The historical
A011/hybrid152k cell was50.70% [50.47,50.93], with a different search budget.
Use complete agent identities, not just network names, when comparing them.

HALF0 still performs substantial game solving: hand compatibility, beliefs,
exact CALL payoffs, and hundreds of local regret updates. It is not a weak
fixed policy that happens to play well. Its success is evidence that these
calculations capture a great deal of useful structure. Near50% against a
fixed opponent is not evidence of low exploitability: two agents can share
important blind spots.

### The network is not the only candidate bottleneck

The current learner has105,367 new labels and115,826 replay rows. Its latest
held-out weighted RMSE is0.07248, versus0.08136 at fit6 on an earlier corpus.
The data and holdout composition changed, so that is not a matched learning
curve. More importantly, most ordinary labels come from32-update search;
only2% receive512-update refinement.

In the [saved timing/quality screen](2026-11-16_16-30-00_5v5_large_ordinary_dense_data.md),
32-update versus512-update targets differed by weighted RMSE0.15685 on the
small early panel (latest claim20),0.06250 at36, and0.04398 at49. The512-update
result is a reference, not an oracle. Still, fitting the32-update teacher
perfectly would preserve its systematic differences. More labels primarily
reduce coverage/sampling problems; they cannot alone remove teacher bias.

Four different uses of compute need distinct checks:

1. **More local CFR updates:** solve the present truncated game more accurately.
2. **More depth / better frontier values:** change that game's approximation to
   the remaining real game.
3. **More data and fitting:** reproduce the teacher on the PBSs search will use.
4. **Persistent policy improvement:** retain useful changes across rounds while
   the ranges, teacher and opponent all change.

The first can converge beautifully while the second is wrong. The third can
improve RMSE while learning the first two's bias. Our global hybrid has explicit
accumulated regrets/averages; the PBS learner retains progress primarily through
the network and replay. Its individual local solves do not provide a global
monotonic-improvement guarantee. This is why I would test target and horizon
quality before making another architecture sweep the main project.

### Are there far fewer interesting positions?

This is a promising hypothesis if it means **far fewer decisions where added
computation changes an important choice**. It is stronger, and less justified,
to claim there are few distinct beliefs or that rare branches cannot matter.

Bluff poker has useful structure:

- No new chance event after the initial deal.
- Fixed, exactly computable terminal claim-truth matrices and bounded payoffs.
- Strictly increasing claims, so the number of remaining raises bounds depth.
- Only246 rank-count hands per seat in this5v5 six-rank game.
- One common initial PBS that can be solved once per frozen model/budget.

These support shared tensor calculations, cheap tactical baselines and terminal
solves. They do not make historical action information irrelevant: it changes
beliefs. Also, a fixed history-dependent opponent or our retained private block
state needs more cache identity than simply the latest claim. ReBeL itself was
tested on Liar's Dice as well as poker, so related bidding-game structure is
already within its scope. [Primary paper](https://arxiv.org/html/2007.13544v2).

**Fresh read-only cache audit:** within each frozen-teacher cycle, exact repeated
PBS/update-budget inputs account for less than0.7% of ply4 rows and essentially
none of the later rows. The first full cheap-data cycle has28,390 ply4 labels,
14,964 public histories, but28,199 distinct PBS/update inputs. Thus simply
deduplicating identical states will not provide a large speedup. This does not
rule out approximate value equivalence or a small set of consequential choices.
Script: `scripts/audit_pbs_dense_duplicates_20261117.py`; result:
`artifacts/pbs_n006_precision_20261117/replay_duplicates.json`.

### Highest-priority direction: adaptive depth with cheap leaves

My preferred research direction is to let compute buy extra **decision-relevant
lookahead**, starting from the strong deterministic baseline. It should be a
public-tree algorithm, not private-hand determinization.

1. Run a cheap broad pass with all legal actions and exact CALL values.
2. Identify frontier regions where an action choice is sensitive to the cutoff:
   competing action values are close, baseline and correction disagree, or a
   stronger local probe changes the preferred strategy/value.
3. Expand those regions by complete response pairs. Some paths may remain at
   four plies while others reach six/eight or an exact terminal subgame.
4. Re-solve the resulting uneven tree, retaining cheap leaves for all branches
   not expanded. Do not remove an action merely because the current policy
   assigns it little probability.
5. Play the sampled block consistently through its retained decisions; hand
   off only at its frontier. Do not reintroduce mid-block re-solving.
6. Train corrections using values from this stronger search, particularly the
   actual opening and later block frontiers used by the policy.

A practical priority heuristic is counterfactual relevance times estimated
decision uncertainty, divided by expansion cost. These are heuristic priorities,
not certified error bounds. Self-play visit frequency alone is insufficient:
an opponent can deliberately enter a weak branch. Keep counterfactual coverage,
occasional broad probes, and the union of important actions across private hands.
Choose the expanded public tree independently of the actual dealt hand. Freeze
the tree within each initial validation solve so averaging remains well-defined.

This differs from the earlier selective B run: a frozen hybrid's favorite moves
are a useful proposal, but should not permanently determine where depth goes.
The new priority is where extra computation changes the continuation decision,
including actions the proposal underestimates. Numeric proximity of claim IDs
is not a strategic reason to allocate depth.

Why use HALF0 as an initial development substrate? It removes neural refresh
cost and moving learned-leaf errors while we test whether adaptive depth buys
strength per second. Then add the learned correction back in a matched test.
HALF0 is a baseline to improve, not a proposed endpoint or an equilibrium bound.

### Strong practical alternative: adaptive tabular coverage in global CFR

Extend the hybrid's exact regret and reach-weighted average storage beyond a
fixed first-four-ply boundary at selected public roots. Let the rest of the
global traversal continue training the neural policy. Promote roots based on
repeated use, regret/decision sensitivity and approximation error, with broad
deviation coverage.

This is different from overwriting100 isolated response roots against a frozen
B suffix: both earlier and later policy components remain trainable and the
traversal updates their induced ranges. Existing regret/average accumulation
provides a concrete way for additional compute to persist.

Storage need not initially be enormous:10,000 roots x246 hands x40 actions x2
float32 arrays is about0.73GiB, before metadata, masks, optimizers and scratch.
Actual legal-action counts and both-seat coverage determine the real budget.
Unknown roots retain neural coverage. This route seems especially attractive
if low deployment/evaluation latency matters as much as strongest search play.

Regret-based pruning is relevant literature, but clipped zero CFR+ regret is
not by itself permission to permanently remove an action. A pruning method
needs its own compatible accounting and revisits. [Best-response pruning](https://proceedings.mlr.press/v70/brown17a.html)
provides a principled example; this proposal does not claim its guarantees.

### Decision after the precision evaluation

No new long training run is launched by this review. The authorized queue
returns to the unchanged learner after the D1 campaign.

The next substantive experiment I recommend is an equal-time compute curve:
more updates at fixed depth versus selectively deeper trees, first using cheap
leaves, then adding correction. Use the same fixed opponents and the same
attacker approximation, with independent scoring. Measure actual wall time,
individual seat strength, solver-selected action changes and target differences.
Do not select an architecture based only on global held-out RMSE.

If N006 has a substantial measured D1 weakness, trace the high-impact exposed
decisions before deciding whether to spend on local convergence, horizon or
training data. If this attacker finds little weakness, that does not certify
equilibrium; strengthen it selectively before declaring the problem solved.
In either case, the desired milestone is a reproducible strength-versus-compute
curve, rather than another long sequence of rounds with decreasing target RMSE.


### 17 November 19:32 UTC

Precision worker failed; artifacts are resumable. See worker.log. The unchanged learner is resumed.

### First-record save failure repaired

The failure was a missing `records/` directory in the new runner, not a solver
or GPU failure. The16GiB opening bank and all4,180 independent scoring prefixes
were already saved. No new precision score had yet been persisted. The runner
now creates the result directory before its first atomic write; a production-
path regression test passes. Coordinator11478 was launched to wait for the
learner's clean checkpoint pause, rerun the gates and resume using saved work.
The target policy and attacker/scoring definitions are unchanged.


### Exact restricted-opening study, 17 November

The follow-up is in [Exact opening attacks and bounded research diagnostics](2026-11-17_21-40-00_exact_opening_attack_diagnostic.md), with a figure and reproducible small JSON bundle.

The new restricted attacker integrates every compatible hand and hidden opening
iterate exactly, then commits to CALL. Once the opening is saved it scores in
seconds on CPU. At the same 512 opening updates, HALF0 -> N006 changes P1 wins
from **51.4146% to 52.1745%**, but P2 from **48.2365% to 46.6983%**. Hybrid152k
scores **49.5013% / 48.9889%** on those respective tests. These are restricted
full-game attacks, not full D1 or exact exploitability. A game-specific extension
proves a full-game gap floor of **1.6171% for N006**, not a gap estimate.

Additional studies measure opening convergence, prefix concentration, modest
GPU batching gains, pilot-only variance reductions and a structural consistency
failure in some neural value-head pairs. A simple consistency repair worsened
target RMSE; no production change was applied. Eleven independent enumeration
tests pass. The larger D1 precision campaign continues unchanged and is still
needed to measure later-play weaknesses; all bounded GPU probes resumed it.


### 18 November 00:23 UTC

Independent precision pilot completed. Frozen scoring/allocation plan:

```json
{
  "fits": [
    {
      "coefficients": [
        0.0,
        1.0
      ],
      "selected": "reply_unit",
      "planning_variance": 0.008958665762713295,
      "pilot_count": 20,
      "losses": [
        0.06057063766846546,
        0.013026142533861536,
        0.008958665762713295,
        0.013003457340322724
      ]
    },
    {
      "coefficients": [
        0.0,
        1.0
      ],
      "selected": "reply_unit",
      "planning_variance": 0.00782478022177148,
      "pilot_count": 64,
      "losses": [
        0.0542003819104649,
        0.008657638618756309,
        0.00782478022177148,
        0.008099418200877636
      ]
    }
  ],
  "requested": [
    146,
    1024
  ],
  "planned": [
    146,
    1024
  ],
  "capped": false,
  "half_width_target": 0.01,
  "interval": "fixed confirmation N; independent coefficient/allocation pilot; conditional on frozen attacker"
}
```
