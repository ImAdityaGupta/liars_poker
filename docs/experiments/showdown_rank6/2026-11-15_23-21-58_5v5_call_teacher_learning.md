# 5v5: diagnose the leaf baseline, then learn from deeper CALL search

<!-- CURRENT RESEARCH SUMMARY -->
## Current findings

**The most useful discovery is a solver problem with belief-dependent half-mixture leaves.** The leaf formula agrees with the explicit restricted game. However, our linear-weighted modified CFR-AVG shortcut can move away from equilibrium as we add updates. Exact reweighting of the same continuation decisions performs far better.

The distinction is concrete: choose a continuation action using the average opponent range, then score that action using the current range. The shortcut instead extrapolates changes in the two hand-value vectors. When a best continuation action switches, the other player's individual hand values can jump; extrapolating those changes is unreliable. This is an explanation supported by the oracle comparison, not a proof covering every previous neural run.

### Same restricted game, different solvers

Mean over three saved PBSs and their seat mirrors. No network or rollout noise is involved. The gap is half NashConv in percentage points for this restricted game only.

| Solver | 128 updates | 512 updates | 2,048 updates |
|---|---:|---:|---:|
| Explicit full restricted game | 0.3231% | 0.0494% | 0.0068% |
| Old modified CFR-AVG | 10.1754% | 16.5376% | 24.4702% |
| Modified + linear regret weights | 14.1877% | 21.6178% | 28.4931% |
| Current-belief oracle | 1.1437% | 0.8069% | 0.6215% |
| Exact average-belief reweighting | 0.6790% | 0.4003% | 0.4127% |

For oracle methods, the reported profile appends a newly optimal suffix at final average beliefs. It is not the realization-weighted average of all earlier suffix policies, so its remaining gap can differ from the explicit solver's. We also record each seat's security value: the old shortcut produces poor opponent-prefix policies even independently of this suffix-averaging distinction.

A cleaner comparison holds fixed the early policy of the player who has no extra leaf decision, and best-responds with the other player throughout the restricted game. This does not depend on which suffix policy we append. The 2,048-update explicit solve supplies lower/upper bounds on the restricted game value.

| 512-update solver | Mean opponent-prefix security loss, bounded (pp) |
|---|---:|
| modified | 5.1277 to 5.1345 |
| current | 0.1409 to 0.1477 |
| average_exact | 0.0206 to 0.0274 |

These are deterministic reference-solve bounds, **not confidence intervals**. They concern selected conditional subgames, not full-game exploitability.

### Supervision and fitting

Generated **516** independently solved targets in 20 minutes, including **99 nonterminal ply-four positions across 49 public groups**. Twelve early positions are held out by public history. Compute and fitting weights reserve 65% for this early frontier, 25% for later nonterminal positions and 10% for terminal tails.

On this small held-out set, selected RMSE was 0.19875 for a CALL residual, 0.18491 for the matched half-mixture residual, and 0.19080 for the compact CALL residual. This does **not** establish that CALL is the better baseline. The half-mixture's poor earlier play cannot be explained solely by its fitting error.

### Decision and current work

Hold the staged three-round CALL-residual training launch. First evaluate the exact-reweighting half-mixture policy with the same horizon and 512 updates as the earlier half-mixture control. This addresses the newly discovered failure directly; another long fitting run would mix solver and learning effects.

Use hybrid152k only for evaluation. Public trajectories are fresh, hands are integrated exactly, and independent hybrid-rollout action controls reduce variance. Fixed coefficients are chosen in advance. These whole-game percentages are **not exploitability**.

| Policy | P1 wins [95% CI] | P2 wins [95% CI] |
|---|---:|---:|
| Old modified half-mixture |49.050% [48.505,49.594]|39.538% [38.541,40.535]|
| Exact-reweighting half-mixture |50.674% [49.911,51.438]|50.404% [49.748,51.060]|

The changes are **+1.62 percentage points for P1** and **+10.87 for P2**. This removes the earlier P2 collapse without learning a correction. These are independent evaluations, not paired differences. The new test used 64 public trajectories per seat and took 13.83 minutes, including its shared opening solve; action controls reduced variance by about 28x/33x in the two seats.

![Whole-game win rates and confidence intervals](../../figures/pbs_half_exact_scores_20261116.png)

**Conclusion:** the solver update was a major cause of the poor half-mixture policy. This result does not establish low exploitability or superiority to our strongest search policies. The fixed-policy formula checks, exact restricted-game checks and whole-game match now point in the same direction.

**Next decision:** preserve this exact baseline as a regression gate. Before restarting correction learning, select a neural update method that passes the same explicit-game test; two predicted hand-value vectors alone cannot be exactly reweighted as though they specified a continuation policy. A matched depth comparison is now meaningful with the corrected baseline. The finite study is complete; no new long learning job has been launched.

This exact reweighting is available because the baseline exposes an explicit continuation policy. An arbitrary network returning two hand-value vectors does not expose the same information; the fix is not automatically a drop-in replacement for every neural search.

### Why an accurate leaf function can still produce bad search

A small example illustrates the risk. Suppose the leaf player chooses between actions with payoffs `[+1,-1]` and `[-1,+1]` against two opponent hands. Moving the opponent belief from 49.9/50.1 to 50.1/49.9 switches the optimal action. The acting player's expected value barely changes, but the opponent's two conditional hand values swap signs.

Our modified linear-average update extrapolates `v_now + (t-1)/2 * (v_now-v_previous)`. A sign flip in an individual hand value can therefore create a large effective update even though the expected game value barely changed. The half-mixture reduces the size of the flip, but does not remove it. This is an explanatory toy, not a numerical measurement from the saved positions.

The exact method selects the action using average beliefs, freezes that action for the current update, and evaluates its payoff against current beliefs. It neither extrapolates the policy switch nor clips the resulting regret update.

```mermaid
flowchart LR
  A[Average leaf beliefs] --> P[Choose continuation policy]
  P --> E[Evaluate that fixed policy]
  C[Current leaf beliefs] --> E
  E --> R[Counterfactual backups and CFR regrets]
```

Because the chosen baseline policy specifies a payoff for each compatible pair of hands, both value heads can be obtained by matrix contractions with the current hand factors. We batch these contractions; no Monte Carlo rollout or neural inference is needed for this baseline.

This diagnoses a failure mode of our modified implementation with this continuation oracle. It does not invalidate previously measured match results, or establish that every earlier neural experiment had the same problem.
<!-- END CURRENT RESEARCH SUMMARY -->
## Status and purpose

**15 November 23:22 UTC — implementation and diagnostic checks.** The previous
half-mixture learner remains paused. This is a finite research sequence on GPU B;
GPU A remains stopped. No new rental or deletion is required.

The user authorized autonomous investigation, stronger frontier supervision,
and a few learning rounds when the checks justify them. This file records the
reasoning and results, including failed hypotheses and changes of plan.

## Evidence motivating the work

Four-ply CALL search scores 49.236% P1 / 49.439% P2 against hybrid152k. The
different half-mixture search schedule scores 49.050% / 39.538% without a
learned correction, and 49.603% / 40.040% with its round-four correction.
The latest matched comparison isolates the correction; it does not isolate
CALL versus half-mixture or search depth. These are fixed-opponent win rates,
not exploitability. See the [matched follow-up](2026-11-15_12-14-35_5v5_half_mixture_matched_followup.md).

The old teacher sampler also spent its early budget on one public key. A
breadth-first replacement reached 17 groups, but much of its higher label
count was cheap terminal work. Early teachers usually searched only two plies.
Therefore more labels or lower aggregate RMSE alone would not establish progress.

## Sequence and decision rules

1. **Baseline diagnosis.** Use saved real PBSs and identical shallow trees to
   compare CALL and half-mixture values/actions against a deeper CALL teacher.
   Audit fixed-seat signs, zero-sum consistency, cache/direct inference and
   the modified CFR-AVG path. Record changes in CALL probability and root action
   distributions. A deeper truncated teacher is a reference, not ground truth.
2. **Stronger frontier data.** Protect nonterminal positions actually queried
   at ply four. Label a broad sample using four free plies with cheap CALL leaves;
   solve fully when at most 12 raises remain. Keep public histories grouped in
   validation; distinguish likely and exploratory queries. Do not spend the
   protected early budget on cheap terminal examples.
3. **Learning gate.** Compare fitting on the new labels, inspect held-out error
   and structural checks, and only then run a short sequence of learning rounds.
   Start with a CALL residual. Keep half-mixture as a matched fitting alternative,
   rather than assuming it must be better because of earlier saved-target RMSE.
4. **Policy checks.** Evaluate with the existing exact hand integration and
   independent hybrid-rollout action controls. Report each seat's percentage and
   95% CI. Hybrid152k supplies evaluation only, never training targets or proposals.

Additional compute should improve the strategic reasoning in the labels. A
four-ply teacher at a sampled ply-four frontier does not make the entire opening
an exact eight-ply solve. Repeatedly solving an unchanged truncated game also
does not constitute learning; the network, collected PBS distribution, and
saved labels must be tracked separately.

## Engineering and preservation

- CUDA required for research; no laptop CPU fallback.
- Check active processes before syncing; use an exclusive GPU lock.
- Reuse the collapsed CALL tree and state-dependent GPU batching.
- Preserve source hashes, seeds, per-stage timings, query provenance, snapshots,
  optimizer/replay state and partial evaluation results.
- Save each completed stage so an interrupted session can resume.
- Retain the previous learner and all existing results unchanged.

## Work log

### 23:22 UTC — initial code review

Confirmed that the current half-mixture teacher is only two plies deep when
more than 28 raises remain. Its budget allocation is by source stratum, without
protecting nonterminal opening queries within that stratum. The new study will
separate these cases explicitly. Existing four-ply CALL evaluations and tuned
kernels will be reused instead of repeating that benchmark.

### 15 November 23:47 UTC

GPU B was verified idle before launch (68 GiB free). The action diagnosis is running; the explicit half-game check and protected-teacher fits are queued serially. Four local tests pass, including direct versus explicit half-game value equality in both seats.

Plan refinement: the half mixture itself describes an explicitly solvable restricted game. Comparing its exact restricted best-response gaps with the leaf implementation separates solver error from a poor continuation assumption.

The proposed learner uses only independently recomputed deeper CALL labels. Ordinary bootstrap values are saved for inspection but excluded from fitting. Start with 1,024 collection trajectories/round: opening-frontier captures are taken within the shared solve, so collecting more gameplay trajectories is not required to expose more opening queries. Three learning rounds are planned after the diagnostic and fitting gates, with controlled policy evaluations after rounds 1 and 3.

Dashboard updated at <http://localhost:18810>; it distinguishes diagnostics, preparation and learning. No previous learner was resumed.

### 15 November 23:57 UTC

Saved-PBS action diagnosis completed. `artifacts/pbs_call_teacher_20261115/diagnosis` contains per-group actions, values and parity checks.

The substitution score changes only the first decision inside the four-ply CALL teacher game; it is not whole-game exploitability. Mirrored rows test seat symmetry, not extra independent observations.

```json
{
  "False": {
    "rows": 96,
    "half_minus_call_probability": -0.326406187555141,
    "half_call_tv": 0.3764605005710682,
    "teacher_gap_percent": 0.041232663517196975,
    "call": {
      "call_probability": 0.898508767131716,
      "root_tv": 0.08809766406614017,
      "substitution_loss_pp": 0.25773811235186866,
      "seat_rmse": [
        0.06412749912878515,
        0.08666979362125603
      ]
    },
    "half": {
      "call_probability": 0.5721025782118687,
      "root_tv": 0.33608495500618574,
      "substitution_loss_pp": 2.018284568105931,
      "seat_rmse": [
        0.1588632359354614,
        0.3020228637117785
      ]
    }
  },
  "True": {
    "rows": 96,
    "half_minus_call_probability": -0.32788790576225324,
    "half_call_tv": 0.37801034530160865,
    "teacher_gap_percent": 0.051692105907325946,
    "call": {
      "call_probability": 0.8990384090381364,
      "root_tv": 0.08855996307795522,
      "substitution_loss_pp": 0.2362935329434587,
      "seat_rmse": [
        0.08702222774363644,
        0.06471306040196112
      ]
    },
    "half": {
      "call_probability": 0.5711505041539245,
      "root_tv": 0.33793870046307956,
      "substitution_loss_pp": 1.85534961412183,
      "seat_rmse": [
        0.3032193033975969,
        0.15844647990949715
      ]
    }
  }
}
```

### 16 November 00:06 UTC

The explicit-game gate stopped at last=13, actor=P1, 2048 updates because a per-hand parity check reached 0.000330 (threshold 0.0001). No learning was launched. The first completed roots already show very large restricted-game gaps for modified CFR-AVG, which numerical parity at this scale cannot explain. Near-tied continuation actions can change the other player's hand values while preserving the scalar EV; the next audit records both and gates scalar EV separately.

Independent ordinary-CFR+ CALL teacher preparation is running (PID2400). Next: compare modified CFR-AVG, a linear-regret variant, current-belief oracle solving and exact average-belief continuation reweighting on three real PBSs and seat mirrors. Six tiny correctness tests pass, including exact-average continuation values against an explicitly expanded tree.

ReBel Appendix I explicitly describes the finite-difference shortcut as empirical, without a general depth-limited convergence guarantee: [paper](https://arxiv.org/pdf/2007.13544). We must separate a payoff-model issue from failure of this shortcut before training further.

### 16 November 00:20 UTC

![Action changes and restricted-game convergence](../../figures/pbs_call_teacher_diagnosis_20261115.png)

These are selected saved PBSs, with at most two rows per public key. A mean here is an offline diagnostic average, not the frequency-weighted effect in played games. The exact restricted-game gap includes both players' best responses, within the explicitly defined half-mixture game only.

### 16 November 00:23 UTC

Protected deeper-CALL teacher preparation completed. Saved old-model queries were relabelled; no hybrid targets were used.

Nonterminal ply-four rows: **99**, including **12** held-out rows. These labels are from four-ply CALL games, not full-game oracle values.

| Fit | Inputs | Initial held-out RMSE | Selected RMSE | Selected update |
|---|---:|---:|---:|---:|
| call_matched | 3156 | 0.26071 | 0.19875 | 1100 |
| half_matched | 3156 | 0.19265 | 0.18491 | 2600 |
| call_compact | 2664 | 0.26071 | 0.19080 | 1700 |

The first two rows isolate the residual offset. The compact CALL row also changes the inputs, omitting the half-mixture features to reduce inference work.

Detailed provenance, convergence gaps and timings: `artifacts/pbs_call_teacher_20261115/preparation`. Lower error alone is not the policy promotion criterion.

### 16 November 00:33 UTC

Oracle solver audit completed. Exact restricted-game gaps; full-game strength is not measured here.

| Mode | 128 updates | 512 updates | 2048 updates |
|---|---:|---:|---:|
| explicit | 0.3231% | 0.0494% | 0.0068% |
| modified | 10.1754% | 16.5376% | 24.4702% |
| modified_linear_regret | 14.1877% | 21.6178% | 28.4931% |
| current | 1.1437% | 0.8069% | 0.6215% |
| average_exact | 0.6790% | 0.4003% | 0.4127% |

### 16 November 00:33 UTC

Decision after the oracle audit: run one matched whole-game evaluation of exact average-belief continuation reweighting,64 public trajectories/seat,512 updates. Keep the same half-mixture, legal actions, horizon and hybrid152k reference as the previous zero-correction experiment. No value network is used.

Why this comes before further learning: the half offset still fits the new CALL-teacher targets slightly better (0.18491 versus0.19875 for matched CALL inputs; compact CALL0.19080). That weakens the case that the baseline itself is the principal problem. The solver audit instead finds a large avoidable approximation error. The staged CALL-residual learner is held for review; no learning run is being silently resumed.

Interpretation detail: oracle profiles below append an optimal one-action continuation at final average beliefs. This is a specific playable suffix, not the realization-weighted average of every earlier suffix policy. Its residual gap need not equal that of an entirely averaged full-game solve. The separately recorded opponent-prefix security values confirm the large modified-solver failure without depending on this suffix-averaging detail. Whole-game replay is the next decision criterion.

### 16 November 00:33 UTC

![Action changes and restricted-game convergence](../../figures/pbs_call_teacher_diagnosis_20261115.png)

These are selected saved PBSs, with at most two rows per public key. A mean here is an offline diagnostic average, not the frequency-weighted effect in played games. The exact restricted-game gap includes both players' best responses, within the explicitly defined half-mixture game only.

### 16 November 00:37 UTC

Decision after the oracle audit: run one matched whole-game evaluation of exact average-belief continuation reweighting,64 public trajectories/seat,512 updates. Keep the same half-mixture, legal actions, horizon and hybrid152k reference as the previous zero-correction experiment. No value network is used.

Why this comes before further learning: the half offset still fits the new CALL-teacher targets slightly better (0.18491 versus0.19875 for matched CALL inputs; compact CALL0.19080). That weakens the case that the baseline itself is the principal problem. The solver audit instead finds a large avoidable approximation error. The staged CALL-residual learner is held for review; no learning run is being silently resumed.

Interpretation detail: oracle profiles below append an optimal one-action continuation at final average beliefs. This is a specific playable suffix, not the realization-weighted average of every earlier suffix policy. Its residual gap need not equal that of an entirely averaged full-game solve. The separately recorded opponent-prefix security values confirm the large modified-solver failure without depending on this suffix-averaging detail. Whole-game replay is the next decision criterion.

### 16 November 00:37 UTC

The initially strict cross-implementation gate stopped before games: after64 CFR updates, the two engines differed by0.00993 in their worst individual hand value. A long iterative trajectory is not a fixed-function parity test when best actions can switch. We therefore checked identical fixed policies/ranges directly (both seats, two-ply action values and four-ply values versus the expanded game). These checks passed; iterative sensitivity is retained in `half_exact_eval/gpu_gate.json`, not hidden by calling the policies identical.

### 16 November 00:49 UTC

![Action changes and restricted-game convergence](../../figures/pbs_call_teacher_diagnosis_20261115.png)

These are selected saved PBSs, with at most two rows per public key. A mean here is an offline diagnostic average, not the frequency-weighted effect in played games. The exact restricted-game gap includes both players' best responses, within the explicitly defined half-mixture game only.

### 16 November 00:51 UTC

Exact average-belief half-mixture solver, no network: P1 **50.674% [49.911, 51.438]**; P2 **50.404% [49.748, 51.060]**, against hybrid152k. 64 public trajectories/seat,512 CFR+ updates, four-ply opening/two early and middle/four at<=20 remaining raises/terminal<=12. Exact hand integration plus independent action controls, fixed coefficient1. Runtime 13.8min. Same horizon and half-mixture assumption as the earlier zero-correction policy; the averaging shortcut is replaced by exact reweighting of its chosen continuation. These are fixed-opponent scores, not exploitability.

### 16 November 00:51 UTC

![Action changes and restricted-game convergence](../../figures/pbs_call_teacher_diagnosis_20261115.png)

These are selected saved PBSs, with at most two rows per public key. A mean here is an offline diagnostic average, not the frequency-weighted effect in played games. The exact restricted-game gap includes both players' best responses, within the explicitly defined half-mixture game only.

### 16 November 00:53 UTC

![Action changes and restricted-game convergence](../../figures/pbs_call_teacher_diagnosis_20261115.png)

These are selected saved PBSs, with at most two rows per public key. A mean here is an offline diagnostic average, not the frequency-weighted effect in played games. The exact restricted-game gap includes both players' best responses, within the explicitly defined half-mixture game only.
