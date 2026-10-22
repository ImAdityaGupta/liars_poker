# 69 claims: first-only responder versus full R1

**21 October correction:** the pilot's R1 was constructed before the batched
P1 response-row overlay fix. Its timing still measures the cheap continuation
path, but policy quality and whole-game comparisons from this pilot are not
reliable evidence for the corrected cheap-responder run.

**Completed 20 October 2026, Vast RTX 5090 instance 55757575.** This is an
isolated sidecar comparison against the completed guarded iteration 2. The
main unbounded worker continued collecting R2. Pilot artifacts are under
`artifacts/cfr69_first_only_R1_vs_full_20261020_1645/` on the VM; source
artifacts are under `artifacts/cfr69_guarded_first_response_v2_20261020/`.

## Matched design

Freeze **P01** as P1's policy when constructing R1. At each nonterminal local
leaf `(c,r,a)`, compare two continuation options with the same depth-one R1
choice at P2's first decision:

- **Full R1:** replan with depth-one R1 at every later P2 decision. Its entire
  100-root value column is already saved in the source run.
- **First-only R1:** use that same R1 at the first P2 decision, then B for all
  later P2 decisions. Collect a new column using eight seeded continuation
  draws per supported raised-leaf/hand-pair entry. The seeds match full R1's
  existing column.

Solve 500 guarded CFR+ iterations at the **same 100 public roots**, with the
same P22 opening, B/J/always-call/R0 columns, chance weights, and B-reference
guard. Replace only the full-R1 column with first-only R1, recomputing the
guard's outside values for that menu. Save this as a separate candidate P02.
The original P02 remains untouched. Compare the columns and saved response
policies, then evaluate the candidate in 64 × 16,384 whole games against a
**fresh full-game depth-one P2 responder**. Its seeds match the existing
million-game evaluation of original P02, allowing a paired comparison.

This isolates the cost and strategic effect of shortening R1's continuation.
The first-only column's Monte Carlo values are still obtained by rollout;
there is no value network in the pilot. Replacing a menu policy changes the
finite guarded game, so a similar leaf mean error alone would not establish
success. The full-responder whole-game score is the primary outcome.

## Measured cost and saved policy

The first-only R1 column took **1,347.56 seconds (22 min 28 s)** of wall time
for all 100 roots while sharing the GPU with the main worker. The source
full-R1 column took **7,254.05 seconds (2 h 1 min)** of summed per-root work:
about **5.38× longer**. These are different timing measures and concurrency
conditions, but both cover the same panel and eight continuation draws per
supported raised leaf. The first-only candidate's guarded 100-root solve took
another **59.93 seconds**. Its million-game evaluation took **240.24 seconds**.

Across 75,772,850 supported raised-leaf/hand-pair entries, the unweighted
mean absolute first-only minus full-R1 payoff value was **0.0170**. The saved
candidate P02 response differs from the original full-R1 P02 by mean
total-variation distance **0.0382** over root/P1-hand rows. These unweighted
diagnostics do not establish equal strategic quality; the whole-game score
below is the primary comparison.

## Full depth-one responder evaluation

Both P02 policies were scored over **64 × 16,384 = 1,048,576** whole games,
using the same sampled deals and random seeds. Each faced its own freshly
constructed *full replanning* depth-one P2 responder. The original P02 score
comes from the [larger guarded-policy rescore](2026-10-20_16-08-00_69_claim_guarded_first_response_precision_and_cost.md).

| P1 policy | P2 win rate | Individual approximate 95% CI |
| --- | ---: | ---: |
| P01 before adding R1 | 52.2730% | [52.2085%, 52.3375%] |
| Original P02 with full R1 column | **52.2499%** | [52.1856%, 52.3142%] |
| Candidate P02 with first-only R1 column | **52.2542%** | [52.1865%, 52.3219%] |

On paired replicate means, the candidate's **P1 win-rate difference from
original P02 is −0.0043 percentage points**, with approximate 95% interval
**[−0.0232, +0.0146] pp**. Against P01, its P1 gain is **+0.0188 pp** with
interval **[−0.0050, +0.0427] pp**. Thus this single meta step produced no
resolved score difference from full-R1 P02 under the fresh depth-one test,
at roughly one-fifth of the column-collection cost. The
original P02's already small +0.0231 pp gain over P01 was positive on its
million-game paired sample; the candidate's gain over P01 is less certain.

This result concerns **one** replacement option after P01, with eight-rollout
payoff tables and one approximate full-depth-one evaluator per P1 policy.
It does not establish that repeated first-only meta iterations retain the
same quality, nor that either P02 is safe against a stronger P2 strategy or
against value-table Monte Carlo error. The next informative test is to add a
first-only option after P02 and check the subsequent policy against full
replanning depth-one P2 again. The full option can remain in the menu
periodically if that test reveals a gap.

The runner is [pilot_cfr69_first_only_responder.py](../../../scripts/pilot_cfr69_first_only_responder.py).
