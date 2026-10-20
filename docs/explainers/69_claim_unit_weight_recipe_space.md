# 69 claims after unit regret weights: which recipe, and how to search for it

**Status:** analysis and proposal, 15 October 2026. Scores and logs read at
14:19 UTC from the first RTX 5090 trainer; scores refreshed at 17:21 UTC,
including A2's continuation to 4B edges. Written to discuss with Codex
before the next runs are designed. Nothing here has been launched.

Related records:

- [Regret-weight proposal (Stages A–C)](../experiments/69_claim/2026-10-15_01-05-46_69_claim_regret_weights_lr_steps_and_additive_q.md)
- [Unit-weight overnight screen](../experiments/69_claim/2026-10-15_04-35-00_69_claim_unit_weight_overnight_screen.md)
- [Precision comparison](../experiments/69_claim/2026-10-15_04-15-00_69_claim_precision_comparison.md)
- [Section 8 of the work-unit explainer](training_work_units_roots_edges_updates_and_fitting.md#8-the-fixed-budget-screens-figures-refreshed-16-october-1032-utc),
  whose last trajectory panel plots these arms

Contents:

1. [Where things stand](#1-where-things-stand)
2. [What unit weights changed, and what to re-check](#2-what-unit-weights-changed-and-what-to-re-check)
3. [Where an iteration's time goes](#3-where-an-iterations-time-goes)
4. [What the regret-fit logs show](#4-what-the-regret-fit-logs-show)
5. [The recipe space and how to split it](#5-the-recipe-space-and-how-to-split-it)
6. [Q-guided expansion](#6-q-guided-expansion)
7. [Proposed sequence](#7-proposed-sequence)
8. [Questions for Codex](#8-questions-for-codex)
9. [Data and caveats](#9-data-and-caveats)

## 1. Where things stand

Every arm below is 69 claims, seed 17, from scratch. They use recursive Q256
baselines, aggregate-then-clip targets, 2048² regret networks, O4 averaging
and depth-one CALL scoring (lower is better). Regret records have **unit
weights** except Wsqrt-8 (√ of the old weight). The target is 200k sampled
own-claim edges per iteration, except A9. All arms use LR 3e-4 and 24 regret
steps unless stated otherwise.

| Arm | Change from W1-8 | 0.1B | 0.5B | 1.0B | 1.5B | 2.0B | Training min to 1B |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **W1-8** | reference: full/8/8 | 0.298 | 0.200 | 0.176 | 0.155 | **0.146** | 27.0 |
| Wsqrt-8 | √ weights | 0.315 | 0.203 | 0.179 | 0.168 | | 27.4 |
| W1-42 | full/4/2 | 0.572 | 0.243 | 0.188 | 0.171 | | 27.0 |
| **A3_F48** | 48 steps | 0.270 | 0.181 | **0.150** | | | 33.3 |
| A4_F96 | 96 steps | 0.261 | 0.190 | 0.154 | | | 58.6 |
| A5_L6_F48 | 48 steps, LR 6e-4 | 0.261 | 0.187 | 0.168 | | | 36.8 |
| **A2_L10** | LR 1e-3 | 0.267 | **0.179** | 0.159 | 0.155‡ | **0.142**‡ | **22.9** |
| A1_L6 | LR 6e-4 | 0.280 | 0.184 | 0.164 | | | 23.7 |
| A8_Q2 | 2 of the 7 uniform slots chosen by Q value | 0.311 | 0.200 | 0.171 | | | 28.0 |
| A6_8_4 | full/8/4 | 0.338 | 0.198 | 0.177 | | | 25.7 |
| A7_12_12 | full/12/12 | 0.275 | 0.198 | 0.179 | | | 279† |
| A9_E1M_F48 | 1M edges/iteration, 48 steps | 0.539 | 0.249 | 0.200 | | | 12.5 |

† A microbatch-controller bug, since fixed. Not a cost of 12/12.
‡ Continued past 1B with Q refitted every 500 iterations instead of every
5 minutes. A2 went on to 4B: 0.135 at 2.5B, **0.131 at 3B** (67 min), 0.136 at
3.5B and 0.136 at 4B. That is the best 69-claim score so far, and flat after
2.5B. A fork from 4B at LR 3e-4 stayed at 0.130–0.131 to 6B. See the [A2 extension note](../experiments/69_claim/2026-10-15_18-31-48_69_claim_a2_lr1e3_extension.md).

Columns are **nominal** edges (iterations × target). Actual sampled edges are
within 2% of nominal, except A9's 0.1B snapshot (86M). Training minutes
exclude O4 averaging and checkpoints.

**Equal-time comparison.** W1-8's training minutes and scores at its
snapshots were 14.4 min (0.200), 27.0 (0.176), 39.9 (0.155) and 52.2 (0.146).
Interpolating:

| Arm | Its time to 1B | Its score | W1-8 at that time | Verdict |
| --- | ---: | ---: | ---: | --- |
| A3: 48 steps | 33.3 min | 0.151 | ≈0.166 | **better on edges and on time** |
| A2: LR 1e-3 | 22.9 min | 0.158 | ≈0.184 | **better on edges, best on time** |
| A1: LR 6e-4 | 23.7 min | 0.165 | ≈0.183 | better on edges and on time |
| A5: 48 steps, LR 6e-4 | 36.8 min | 0.168 | ≈0.160 | worse on time |
| A4: 96 steps | 58.6 min | 0.154 | 0.146 already at 52 min | worse on time |
| A8: Q2 | 28.0 min | 0.171 | ≈0.175 | within noise |
| A9: 1M edges | 12.5 min | 0.200 | ≈0.201 | level |

A1 and A2 do the same work per iteration as W1-8, yet logged 23–24 minutes to
1B against W1-8's 27.0. Part of that is W1-8's slower fixed-batch first 500
iterations, so their time advantage is somewhat overstated. Their per-edge
advantage is not affected.

**Against the June production policy J** (240 minutes, about 75B edges), W1-8
at 7,500 iterations (1.5B edges) won 51.25% head-to-head (95% interval
51.21–51.30%, 200 reps per hand pair and seat). That is the first 69-claim
policy to beat J, and it used about 1/50 of J's sampled edges. A2, continued
to 4B edges, does better: 52.03%, 52.13% and 52.32% at 12,500, 15,000 and
20,000 iterations.

**Noise.** Each depth-one score has about ±0.0045 of Monte Carlo error.
Identical runs have differed by 0.015 at a single snapshot (the two screens'
duplicate full/8/8 at 1,500 iterations). A single-seed difference under about
0.015 is therefore suggestive, not established. A3's lead (0.025 per edge,
about 0.015 per minute) and A2's (0.018 per edge, about 0.026 per minute)
are the first unit-weight differences clearly beyond that.

## 2. What unit weights changed, and what to re-check

Under the old rule, each regret record was weighted by 1/(probability that
the traverser's own claim sampling reached it). This gave tiny effective
sample sizes: about 3% for full/8/8 and 0.1–0.4% for full/2/2–full/8/2.

Under the current selection rule (CALL, the top-regret claim, then uniform
draws), that probability depends only on the traverser's information. So
every visit to one information set carries the same weight, and dropping the
weight leaves each information set's target unchanged. Strategy-record
weights and the 1/p corrections inside action values must stay.

The same recipes with the old weights and with unit weights, at 0.5B edges:

| Recipe | Old weights | Unit weights | Gain |
| --- | ---: | ---: | ---: |
| full/8/8 | 0.251 | 0.200 | 0.051 |
| full/8/4 | 0.308 | 0.198 | 0.110 |
| full/4/2 | 0.351 | 0.243 | 0.108 |

At 300M edges, W1-8 (0.215) is already below every arm of both earlier screens,
including 96 fit steps under old weights (0.232).

**The consequence:** conclusions drawn under the old weights may have been
compensations for degenerate weights rather than real properties of the
recipe. Two are already overturned: "sustained width wins" and "keep breadth
down the tree" (8/4, 8/8 and 12/12 are now within 0.003 of each other at 0.5B
and 1B). The 18-claim work mostly used full own expansion, where every weight
is 1, so it is largely unaffected.

| Old conclusion | Why it may change | Check |
| --- | --- | --- |
| Sparse trees lose (full/2/2, full/4/2, full/8/2 at the bottom) | They had the worst effective sample size. W1-42 now trails W1-8 by only 0.012–0.016 at 1–1.5B, against about 0.10 before. It also closes almost none of its fit gap (section 4), so it may be under-fitted rather than too sparse. | Continue W1-42; rerun full/4/2 with 48–96 steps |
| Wide first, narrow later is worse (full/30/15/2 behind full/8/8) | Its 2-claim tail had collapsed weights | One unit-weight full/30/15/2 or full/12/6/2 arm |
| Best regret LR is about 3e-4; 1e-4 is too slow | The effective batch is about 30× larger now. At 24 steps, 1e-3 (A2, 0.158) and 6e-4 (A1, 0.165) beat 3e-4 (0.176) at 1B. At 48 steps, 6e-4 (A5, 0.168) is worse than 3e-4 (A3, 0.151). | Done for higher LR. Nothing yet tests lower LR, decay, or 1e-3 beyond 24 steps |
| More fit steps help early only | Under unit weights, 48 steps leads by 0.024 at 1B and wins on time | Done: A3, A4 |
| 200k edges per iteration, and the roots-versus-breadth balance | Calibrated under old weights. A9 was also under-fitted (section 4). | Section 7, step 1 |
| 30 claims: risk-guided and decision-aware allocation do not help; sparse guided does | Every 30-claim sampled-expansion run had the same weights | A 30-claim unit-weight fork, scored with the precise evaluator |

The 30-claim fork is the strongest single check of the whole weight story.
At 30 claims we can score against a far stronger reference than the depth-one
CALL score. If unit weights help there too, the 69-claim results are not an
artefact of the scoring proxy.

## 3. Where an iteration's time goes

Medians from each arm's `training.jsonl` (iterations after 100, first RTX 5090):

| Arm | Iteration | Traversal | Regret fit | Strategy fit |
| --- | ---: | ---: | ---: | ---: |
| W1-8 (24 steps) | 0.306 s | 0.154 | 0.116 | 0.037 |
| A3 (48 steps) | 0.390 s | 0.125 | 0.221 | 0.040 |
| A4 (96 steps) | 0.703 s | 0.176 | 0.471 | 0.054 |
| A9 (1M edges, 48 steps) | 0.682 s | 0.389 | 0.257 | 0.034 |

A rough cost model that fits these:

- **Regret fit:** about **4.8 ms per step** for both players together, at
  4,096 rows per player per step, roughly regardless of edges per iteration.
- **Traversal:** about **0.09 s + 0.29 s per million edges**. The fixed part
  reflects 20–30 sequential depth steps of small kernels. That makes small
  iterations latency-bound: 5× the edges costs only 2.5× the traversal time.
- **Between blocks:** O4 averaging costs about 140–160 s per snapshot, plus
  checkpoint writes. That's outside the training minutes above.

So W1-8 spends about 38% of each iteration in the regret fit, A3 57% and A4
67%. Fit effort is now the main thing that determines time per iteration.

**Precision is not the lever.** BF16 inference sped a whole iteration by
only about 4% (0.292 → 0.281 s), and quality matched at 10,500 iterations
(0.1459 BF16, 0.1454 FP32). The useful levers are fit effort and iteration
size, and whether bigger regret batches per step cost less than more steps.

## 4. What the regret-fit logs show

### What is logged

There are no per-step loss curves. Each iteration logs the mean minibatch loss
over its fit (`regret_loss`), whose scale depends on the targets, so it isn't
comparable across arms. Each iteration also logs a before/after measurement
on that iteration's visited information sets (`regret_fit_metrics`, per
player). These are L1 sums over legal actions, weighted by visit count and
divided by the total target magnitude:

- **n**: how far the network was from its targets before the fit;
- **m**: how far the predictions moved during the fit;
- **e**: how far the network is from its targets after the fit;
- **r = m/n**: the movement ratio the LR controller was built around.

The informative derived number is **1 − e/n, the share of the gap the fit
actually closed.**

### The numbers

Medians over iterations 4,001–5,000. W1-42 uses 7,001–7,500; A9 uses 801–1,000.

| Arm | Steps / LR | Gap closed, first / second player | r, first / second | Score at 1B |
| --- | --- | ---: | ---: | ---: |
| A4 | 96 / 3e-4 | **24% / 15%** | 0.65 / 0.58 | 0.154 |
| A5 | 48 / 6e-4 | 16% / 10% | 0.59 / 0.55 | 0.168 |
| A3 | 48 / 3e-4 | 11% / 10% | 0.53 / 0.49 | 0.152 |
| A7 (12/12) | 24 / 3e-4 | 10% / 8% | 0.50 / 0.49 | 0.179 |
| A2 | 24 / 1e-3 | 9% / 4% | 0.54 / 0.51 | scoring |
| A8 (Q2) | 24 / 3e-4 | 8% / 5% | 0.50 / 0.46 | 0.171 |
| W1-8 | 24 / 3e-4 | **4% / 5%** | 0.48 / 0.44 | 0.176 |
| A6 (8/4) | 24 / 3e-4 | 4% / 2% | 0.46 / 0.41 | 0.177 |
| W1-42 (4/2) | 24 / 3e-4 | **≈0% / ≈0%** | 0.50 / 0.43 | 0.188 |
| A9 (1M edges) | 48 / 3e-4 | **1% / 0%** | 0.41 / 0.38 | 0.200 |

The data per iteration is small. full/8/8 produces about 8k regret records for
the first player and 11.5k for the second, nearly one visit per information
set. 24 steps × 4,096 rows is about 98k rows per player, so W1-8 already
passes over its records 8–12 times per fit.

### What it suggests

1. **The fit barely tracks its targets.** At 24 steps, predictions move by
   about half the gap (r ≈ 0.48), yet the gap shrinks by only about 4%. Most
   of the movement is not towards the targets. This is why fit effort matters
   so much more than the movement ratio suggested.
2. **The limit is optimisation, not too little data.** The fit already sees
   each record about ten times, so more of the same data is not the issue.
3. **There is a best amount of movement per update, and it is easy to
   overshoot.** At 24 steps, raising the LR helps: 6e-4 scores 0.165 and 1e-3
   0.158, against 0.176 at 3e-4. At 48 steps, raising it to 6e-4 hurts: A5
   closes more of the gap than A3 (16% against 11%) yet scores 0.017 worse.
   So 24 steps at 3e-4 under-moves, while 48 steps at 6e-4 over-moves. At a
   similar total movement, more steps at a lower LR does better (A3 0.151
   against A1 0.165). Why overshooting hurts has two candidate explanations,
   and current logs cannot tell them apart:
   - **Drift.** Each fit changes the network everywhere. Information sets not
     visited this iteration have no target pinning their cumulative regret,
     so they are moved arbitrarily, more so at a higher LR.
   - **Fitting noise.** Each target is a single-visit sample. Closing the gap
     faster at a high LR absorbs more of that noise. More steps at a lower LR
     average gradients instead.

   A drift probe and a held-out gap (section 7, step 0) separate the two.
4. **Two comparisons were confounded by under-fitting:**
   - **A9:** 48 steps on about 5× the records is under one pass, and it
     closes about 1% of its gap. Its loss per edge reflects under-fitting
     more than iteration size.
   - **W1-42:** sparse trees give larger, noisier targets, and 24 steps
     closes almost none of that gap. Sparse recipes may need more fitting,
     not the same amount.
5. **Breadth affects how well targets can be fitted.** At the same 24 steps,
   12/12 closes 10%/8%, 8/8 4%/5%, 8/4 4%/2% and 4/2 about 0%. So expansion
   and fit effort interact, through target quality.
6. **r is stable over training, while n falls** (from about 0.10 at 1,000
   iterations to 0.03 at 10,000 for W1-8). Per-iteration increments shrink
   relative to cumulative regrets, as expected. r alone does not tell a
   good fit from a bad one.

These are one seed per arm and medians of noisy per-iteration measures.
Point 3 in particular is a hypothesis to test.

## 5. The recipe space and how to split it

Four open dimensions:

1. **Edges per iteration**, and whether it should grow during training.
2. **Regret-fit effort per iteration:** steps, rows per step, LR, and possibly
   the fit's form (full batch, anchoring).
3. **Own-claim expansion:** schedule widths, and uniform or proportional draws.
4. **Q guidance:** whether some expansion slots are chosen by a learned score.

Gridding all four at once is far too expensive. Two kinds of knob are judged
differently:

| Kind | Knobs | What they change | Judge by |
| --- | --- | --- | --- |
| Compute allocation | 1, 2 | how wall time splits between making data and learning from it | quality per **minute** |
| Estimator design | 3, 4 | how much each edge tells the fit | quality per **edge**, then checked per minute |

The strong couplings:

- **1 and 2: strongly coupled.** More edges per iteration means more records,
  which need proportionally more fitting. A9 shows what happens otherwise.
  So the fit should be expressed **per unit of data** (rows per record, or steps
  per 200k edges), not as a raw step count.
- **3 and 4: strongly coupled.** Guidance can only matter where breadth is
  scarce. At full/8/8 the 30-claim precedent and A8 both suggest little to gain.
- **2 and 3: moderately coupled (new).** Breadth changes how fittable the
  targets are (section 4, point 5). Sparse recipes need to be compared at
  their own best fit effort, not at 24 steps.
- **1 and 3, and 2 and 4, look weak.** Check them once at the end, not by
  gridding.

That splits the space into two two-dimensional problems run in sequence:
first the compute allocation on full/8/8, then estimator design at the chosen
compute point, with the fit effort re-tuned per schedule.

**Forks rather than from-scratch runs.** Early differences wash out, and the
late regime is what a long run lives in. Forking several arms from one
checkpoint gives a paired comparison from the same state, at a fraction of
the cost. Use from-scratch runs only where the early phase is the question.

## 6. Q-guided expansion

### What the slots are

In a schedule name such as full/8/8, each number is the claims expanded at one
of the traverser's own decisions. CALL is always expanded on top.

| Decision | full/8/8 | full/4/2 |
| --- | --- | --- |
| First own decision | all 68 claims | all 68 claims |
| Second | 1 top-regret + 7 uniform draws | 1 top-regret + 3 uniform |
| Third and later | 1 top-regret + 7 uniform | 1 top-regret + 1 uniform |

The first decision is fully expanded everywhere, so guidance can only act from
the second decision on. **"+2 guided"** keeps everything above and adds two
claims chosen by a score: full/4/2 + 2 expands 6 claims at the second decision
and 4 later. **"+2 uniform"** adds two random claims instead (effectively
full/6/4). Comparing the two separates "the score chose well" from "more
breadth".

**A8_Q2 was not additive.** It turned 2 of the 7 uniform draws into Q picks,
keeping breadth at 8. It ranked claims by Q value, used unit weights with a Q
that sees both hands, and ran on full/8/8, where guidance has least to do.
That makes it a weak test of the idea; its +0.006 per edge at 1B is within noise.

### What a guided slot buys

An unexpanded claim's value comes from the recursive Q baseline. An expanded
claim gets a real subtree value. The error left on an unexpanded claim is
therefore Q's residual error. Expanding a claim removes that error from the
**parent's** regret target. The extra records below it are a side effect.
So the score should rank claims by how much a baseline error there would hurt:

- **Risk:** σ_a, the predicted size of Q's residual for claim a. With a fixed
  budget, sampling claims with probability roughly proportional to σ_a
  minimises variance.
- **Relevance:** under CFR+, a claim with deeply negative regret has zero
  probability. An error on it matters only if it could push the regret above
  zero. So discount by the chance the claim matters, for example
  **σ_a × Φ((Â_a + m)/σ_a)**, where Â_a is Q's advantage for the claim and
  m a margin. An alternative is ranking by an optimistic bound **Â_a + κσ_a**.

Under this score, a confidently terrible claim scores near zero; an uncertain
but plausible claim scores high; a claim that already looks good but has
small σ scores low, because Q already knows its value. Ranking by Q value
alone, as A8 did, picks the last kind.

### The bias problem

With the current rule, the probability that the traverser's own sampling
reaches a record depends only on what the traverser knows. Unit weights are
then safe (section 2). A Q that sees **both** hands breaks this.

**Example.** Suppose Q tends to pick "pair of 5s" at the second decision when
the opponent holds a 5. Then "pair of 5s" is expanded with probability 1 in
those deals, and with probability 7/67 ≈ 0.10 by uniform draw in others.
Records at every later information set under that claim come about 10× as
often from deals where the opponent holds a 5. The regret network, which
cannot see the opponent's hand, learns regrets as if the opponent usually
holds a 5.

### Fix 1: partial weights

Weight away only the distortion that guidance added. For each guided decision
on a record's path, multiply its weight by

  (inclusion probability without guidance) / (actual inclusion probability)

| Deal | Actual | Without guidance | Weight factor |
| --- | ---: | ---: | ---: |
| Q picked the claim | 1 | 7/67 ≈ 0.104 | 0.10 |
| Uniform draw picked it (2 slots now taken by Q) | 7/65 ≈ 0.108 | 7/67 ≈ 0.104 | 0.97 |

Each deal then counts in proportion to how often it would arrive without
guidance, so the mix of opponent hands at each information set is correct
again. Any reference that depends only on traverser information would work.
The unguided probability keeps the factors between about 0.1 and 1, so the
effective sample size cannot collapse as it did under the old weights.

The records below a guided pick are downweighted, so the extra data there
counts little. The gain shows up at the **parent**, whose own record weight
does not involve its own selection: in exactly the deals where the score
judged the claim important, its target uses a real subtree value instead of
Q's guess.

**Implementation:** the runner already tracks path inclusion probabilities
(they were the old weights). This needs the unguided probability tracked
alongside the actual one. The action-value 1/p corrections still use the
actual probability (1 for a guided pick).

### Fix 2: traverser-only guidance

Compute the score only from what the traverser knows. The relevance term can
come from the regret network, which is already traverser-only. σ would need a
risk model trained on traverser features. Unit weights then remain exactly
unbiased with no extra machinery. The cost is per-deal sharpness: the score
cannot react to the opponent's actual hand.

Fix 1 is probably easier to build first. Fix 2 is cleaner if it works.

### The 30-claim precedent

None of the 30-claim tests ranked by Q value. All allocated by Q's residual
uncertainty, with top-2 regret guarantees and a positive floor for every
claim. All ran under the old weights.

| Test | Regime | Result |
| --- | --- | --- |
| [Risk-guided](../experiments/30_claim/2026-10-10_23-55-16_30_claim_risk_guided_expansion.md) | about 68% of edges expanded | No gain |
| [Decision-aware](../experiments/30_claim/2026-10-11_11-25-31_30_claim_decision_aware_risk_allocation.md) | same, plus downweighting dominated claims | Slightly worse |
| [Sparse edge selection](../experiments/30_claim/2026-10-13_02-56-48_30_claim_sparse_edge_selection.md) | full/4/2 | **Guided clearly better** (0.013–0.017 at every snapshot) |

Guidance did nothing when most of the tree was already expanded, and helped
clearly in the one genuinely sparse test. That points the 69-claim test at
sparse bases.

## 7. Proposed sequence

### Step 0: logging (cheap, no new arms)

- **Per-step loss** for one iteration in 50, at steps 1, 2, 4, … up to S.
  Shows whether fits are still improving at 24 or 48 steps.
- **Drift probe:** a fixed set of about 20k information sets sampled from
  earlier iterations. Log the mean absolute prediction change per iteration,
  as a share of the movement on visited sets.
- **Held-out gap:** hold out about 10% of each iteration's information sets
  from the fit, and log the share of their gap that closed. That separates
  real learning from memorisation.
- **Effective passes:** steps × rows per step ÷ regret records, per player.

### Step 1: the compute frontier on full/8/8 (forks)

Fork from W1-8's latest checkpoint (about 2B edges) if it is available, and
run each arm for about 1B edges. Compare quality per minute (and per edge)
against a plain continuation.

| Arm | Edges / iteration | Regret fit per iteration | Fit per 200k edges | Question |
| --- | ---: | --- | --- | --- |
| F0 | 200k | 24 × 4,096, LR 3e-4 | 24 steps | control (W1-8 continued) |
| F1 | 200k | 48 × 4,096, LR 3e-4 | 48 steps | A3's recipe late in training |
| F2 | 200k | 96 × 4,096, LR 1.5e-4 | 96 steps | lower LR with more steps: does accuracy, not distance, matter? |
| F3 | 200k | 24 × all records (about 10k rows per player) | full batch | bigger batches instead of more steps |
| F4 | 1M | 240 × 4,096, LR 3e-4 | 48 steps | A9 fitted properly |
| F5 | 1M | 60 × 16,384, LR 3e-4 | same rows as F4 | the same fit in fewer, larger steps |

If F4 or F5 wins late but large iterations lost early, the schedule writes
itself: start at 200k and grow.

A1 and A2 have now reported: at 24 steps, LR 1e-3 is the best per minute so
far. Two arms worth adding here: 1e-3 at 48 steps (does the higher LR still
help with more steps, or overshoot as 6e-4 did?), and 24 steps at 1e-3 forked
late (does a high LR stay good, or does it need decay as J's schedule did?).

If step 0 shows drift is large, add an **anchor** arm. It would add a sample
of previously fitted information sets to each fit, with their current
predictions as targets.

### Step 2: expansion and guidance at the chosen fit

Use step 1's fit, re-tuned for each base. The sparse base probably needs more
steps than full/8/8 (section 4, point 4).

| Arm | Base | Added at each later decision | Weights |
| --- | --- | --- | --- |
| G0 | full/4/2 | nothing | unit |
| G1 | full/4/2 | +2 uniform | unit |
| G2 | full/4/2 | +2 by risk × relevance | partial |
| G3 | full/8/8 | +2 uniform | unit |
| G4 | full/8/8 | +2 by risk × relevance | partial |

Optional extras:

- **G5:** full/4/2 + 2 chosen by Q value, with partial weights. Tests whether
  risk beats value.
- **A unit-weight full/30/15/2 or full/12/6/2 arm**, to recheck "wide first".

**Reading the result:** if G2 beats G1 but G4 does not beat G3, guidance is a
way to get dense-quality updates from cheaper sparse trees.

The σ model needs porting from the 30-claim runner. A first version can skip
σ and rank by Â_a + κ × (a fixed or count-based uncertainty).

### Step 3: combine and confirm

- **Combine the winners into a schedule:** edges and fit growing with
  training, possibly with LR decay. J's recipe did roughly that: roots 4k → 16k
  per player and LR 1e-3 → 1e-4.
- **A second seed** of the leading recipe to measure run-to-run noise.
- **Head-to-head matches** between finalists and against J at equal edges and
  equal time. These resolved a 1.25-point edge with a ±0.04-point interval,
  much finer than depth-one scores.
- **A 30-claim unit-weight fork** scored with the precise evaluator.

## 8. Questions for Codex

1. Is W1-8's checkpoint at 10,000 iterations the latest rolling checkpoint,
   and can several arms fork from it at once?
2. How does regret-fit time scale with rows per step? Is a 4,096-row step
   launch-bound, so that 16k rows cost much less than 4×?
3. How easily can the runner track unguided and actual inclusion
   probabilities per path, for partial weights?
4. Can the 30-claim risk model (σ) be ported to the 69-claim runner, and can
   it be trained on traverser-only features?
5. Should the LR controller be retired for these runs? Its 0.7–0.95 band for
   r came from 18 claims, and section 4 shows r says little about fit quality
   here.
6. Is there disk and time headroom on the second 5090 for step 1's forks,
   alongside the overnight rotation on the first?

## 9. Data and caveats

- **Scores:** `artifacts/cfr69_unit_weight_overnight_20261015/depth1_results.json`
  on the first trainer (it also holds Stage A scores), read at 14:19 UTC.
- **Timing, edges and fit metrics:** each arm's `training.jsonl` and
  `snapshots.jsonl` under `artifacts/cfr69_regret_weight_stage_a_20261015/`
  and `artifacts/cfr69_unit_weight_overnight_20261015/`.
- **Frozen trajectory data** (12:40 UTC):
  [`cfr69_unit_weight_trajectories_20261015.json`](../data/cfr69_unit_weight_trajectories_20261015.json).
  [`scripts/summarize_cfr69_unit_weight_fits.py`](../../scripts/summarize_cfr69_unit_weight_fits.py)
  rebuilds the section 4 table on the trainer (read-only).
- **Caveats:**
  - One seed per arm.
  - Depth-one CALL scores are a proxy for exploitability.
  - Wall-time comparisons exclude O4 and checkpoints, and assume the same
    host.
  - W1-8's first 500 iterations used a fixed traversal batch; every other arm
    used the adaptive controller throughout.
  - A7's minutes are unusable (controller bug).
  - Fit metrics are medians of single-iteration measures over 1,000-iteration
    bins.
