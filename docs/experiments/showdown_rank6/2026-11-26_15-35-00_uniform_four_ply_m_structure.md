# Uniform four-ply search: improving the continuation model

## Question

Can a different continuation model improve actual play, with the search tree
and computational budget held fixed? Explicit CALL versus M remains present
in every candidate. We are changing the model behind the continuation option.

The previous G0 experiment exposes why this matters: it wins fixed matchups
against H152 and C4, yet allowing two minimum raises before D1 exposes a
weakness. Head-to-head wins alone do not establish lower exploitability.

## Queue change

On 26 November the old precision queue was retired. Only G0 against its own
**minimum raise twice, then D1** continues to 256 trajectories per seat.
All existing matchups, N=0/N=1 records and openings remain saved. No further
top-ups of those panels are scheduled. The M study follows on the same GPU.

The first replacement process encountered the old worker's flock during
shutdown, before scoring. The handoff now waits for the lock to be available;
the replacement was verified advancing. No completed games were lost.

## Small experiment sequence

1. Fit several model classes on the same saved data and split.
2. Check correctness and measure actual full-size solver cost.
3. Build uniform four-ply policies for a matched dense fit, the most promising
   compact model, and the range-conditioned model if its checks/cost pass.
4. Evaluate each against its own D1 and minimum-raise-twice-then-D1. Start with
   16 trajectories per seat per panel; extend promising comparisons to 32/64.
   Reuse the existing C2 results as context, not as a perfectly matched control:
   its older later-solve implementation has some numerical/layout differences.

No model is declared better merely because it fits the saved labels better.
Small initial policy panels are a screen and cannot rule out close alternatives.

## Models

| Arm | Continuation structure | What it tests |
|---|---|---|
| Dense | One projected 246 × 246 matrix per claim, newly fitted | Matched fitting control |
| Rank 16 / 64 | Bounded low-rank matrix per claim | Whether parameter sharing/generalization improves play |
| Hand features | Bilinear matrix of bias and exact per-rank multiplicities | Whether game features give useful sharing between hands |
| Ranges | Two bounded matrices per claim, mixed by a public range-dependent scalar | Whether one matrix loses important PBS information |

Compact models compile to ordinary dense matrices before search: they add no
runtime neural inference. The range model takes both normalized actor-relative
reach vectors and the latest claim. It has separate per-claim linear weights
for both ranges, followed by a sigmoid. It does not observe the actual dealt
hand. Both value heads use exactly the same mixture.

The two experts start on opposite sides of the old matrix, so their mean is
the old matrix. We monitor gate variation and expert separation. We do not
force them apart with a penalty: if they converge together that is evidence
that this fit has not found useful specialization.

## Fitting and limitations

- Saved expanded-tree targets from the original-M 8,192-update teacher,
  separately solved frontier targets, and validated historical replay.
- Split by SHA256(public history) modulo five: all examples for one history
  remain on the same side. Count/rejection audit saved in `dataset.json`.
- Each batch: 32 expanded-tree, 32 frontier, 64 historical examples.
- Initial 2,000-update screen, extended to 20,000 because fitting takes only seconds per 2,000 updates; Adam learning rate 0.003. Checkpoints at 250,
  1,000, 2,000, 4,000, 8,000, 12,000 and 20,000. Same hand weighting and Huber loss; small payoff correction
  regularizer. Selection uses equal weight on expanded/frontier held-out RMSE.
- Labels are approximate teacher values, not exact equilibrium ground truth.
  Many histories have only one PBS: this screen alone cannot prove that the
  range gate generalizes to several distributions at the same history.
- The range gate changes payoffs as CFR ranges change. It is an experiment
  with a value oracle, not a fixed-payoff-game convergence guarantee. A low
  restricted-game gap is not a certificate for the real policy.

## Search and evaluation held fixed

- Full uniform four-ply opening; no added selective edges; 4,096 alternating
  CFR+ updates with linear own-reach averaging.
- Commit to the opening's frontier; no new solve at the second own decision.
- Later: two plies plus 4,096 added edges, two growth stages × 16 selection
  updates, 512 final updates; existing root gadget (weight 1).
- Exact terminal solving at the existing last-ten-claims cutoff.
- Same matrix model in opening and later solves.
- Range mixture refreshed once per full CFR update, shared by its two player
  updates. At export/inspection it is evaluated at the average-policy PBS.
- Evaluation keeps private-hand integration and hybrid action controls; same
  trajectory seeds across candidate panels. Attackers query each candidate's
  actual policy and cannot see hidden search randomness.

## Efficiency and correctness gates

No dense matrix per frontier: group leaves by claim, contract each fixed expert
against the reaches, then mix vectors. CUDA graphs remove repeated Python
launch work. Benchmark both a later four-ply tree and the full opening before
committing to policy builds. All GPU work is serialized after the G0 top-up.

Checks: identical experts reproduce static M; range rescaling and seat swapping;
zero-sum value heads; independent materialized-matrix contraction; eager versus
CUDA-graph solves; finite policy rows. Use small numerical tolerances.

Only small models, reports, playable compressed openings and individual scores
are saved. No new multi-gigabyte resumable search buffers. Existing artifacts
are preserved; refuse a new export if its disk reserve is insufficient.

## Files and live results

- Code: `scripts/pbs_m_structure.py`, `scripts/pbs_range_m_engine.py`,
  `scripts/run_pbs_m_structure.py`.
- GPU checks: `tests/check_pbs_m_structure_gpu.py`.
- VM output: `artifacts/pbs_sog_learning_lab_20261121/m_structure_20261126`.
- Dashboard: [M study](http://localhost:18113/mstudy).

Results and decisions will be appended below as stages complete.

### 15:40 UTC — numerical validation passed; fitting started

All seven GPU checks passed: identical experts match the static engine in both
seats; range rescaling; seat swap; zero-sum values; eager/CUDA-graph parity;
independent dense contraction. Maximum value zero-sum residual: **1.01e-8**.

The first endpoint fixture compared a direct float32 payoff with a reconstructed
`CALL + (payoff - CALL)` payoff. They were slightly different; three nearly
indifferent policy entries differed by up to 0.00112 after 16 updates. Comparing
the identical stored payoff resolved the discrepancy without loosening the
policy tolerance. The range contraction now uses base plus gated difference,
which also avoids redundant cancellation when the experts agree.

G0 N=2 was at 200/seat before the study began. It is temporarily paused in
memory for this finite fitting/check phase and automatically resumes afterward;
policy builds wait for its 256/seat completion. Its earlier openings and all
completed scores remain intact. No other old top-up will resume.

### 15:44 UTC — initial fits and actual full-opening timings

All 32,768 expanded teacher rows and 256 fresh frontier rows passed validation.
Of 71,725 historical rows, 675 incompatible PBSs and one incoherent value row
were excluded, retaining 71,049. Held-out counts: 6,539 expanded histories,
52 fresh frontier rows and 14,073 historical rows. The fresh-frontier validation
set is small; avoid treating tiny RMSE differences as firm rankings.

Best held-out checkpoints from the initial 2,000-update screen:

| Model | Expanded fit RMSE | Frontier fit RMSE | Historical fit RMSE | Fit seconds |
|---|---:|---:|---:|---:|
| Dense refit | 0.3320 | 0.2682 | 0.2672 | 15.4 |
| Rank 16 | 0.3248 | **0.2397** | 0.2693 | 16.1 |
| Rank 64 | **0.3226** | 0.2440 | 0.2723 | 14.9 |
| Hand features | 0.3545 | 0.2578 | 0.2755 | 16.0 |
| Two range experts | 0.3306 | 0.2655 | **0.2664** | 19.3 |

This suggests useful sharing in low-rank models, but equal optimizer steps do
not imply equal convergence across parameterizations. Since fitting is cheap,
extend each to 20,000 updates and select by the same held-out criterion before
policy construction. The initial models/curves are retained in `screen_2000`.

The range gate is active (overall standard deviation 0.416, expert payoff RMS
difference 0.152 at 2k), but those statistics alone could reflect differences
between claims. A separate ablation replaces the gate with its **training-set
mean within each claim**. This tests whether using ranges adds predictive value
over the same experts mixed into one static matrix. It is not a policy result.

Measured on the actual RTX 5090, 246 hands, all legal claims:

| Model | Full four-ply opening, seconds/update | 4,096-update estimate | Later four-ply tree, seconds/update |
|---|---:|---:|---:|
| Fixed dense M | 0.0591 | 4.03 min | 0.00964 |
| Range-conditioned M | 0.1325 | 9.05 min | 0.01922 |

Opening has 1,024,235 edges; later timing starts after claim 35 and has 57,915.
These timings exclude construction/export/evaluation. The dynamic model is
about 2.24× slower per opening update and fits comfortably on this GPU.
We have **not yet established a playing-strength improvement**.

### 16:00 UTC — longer screen complete; policy queue validated

The final selected fits are shown in the live table below. Rank 16 remains
the best compact model by the predeclared selection criterion: frontier mixed
RMSE **0.2385 versus 0.2560** for dense. Its frontier posterior-weighted RMSE
also improves, **0.1819 versus 0.1862**. It is worse on expanded-tree posterior
RMSE (0.2098 versus 0.2019), so the improvement is not universal.

The range experts are genuinely using ranges, not merely selecting a different
constant matrix per claim. Within-claim gate standard deviation is **0.240**.
Freezing each gate to its training-set mean changes held-out errors as follows:

| Held-out group | Dynamic range gate | Fixed mean gate |
|---|---:|---:|
| Expanded tree | 0.3122 | **0.3098** |
| Fresh frontier | **0.2539** | 0.2784 |
| Historical replay | **0.2554** | 0.2979 |

Thus specialization helps two groups but slightly hurts another. This is
predictive evidence; the actual policy evaluations are still pending.

**Additional fitting issue identified.** When the model predicts CALL is
better, the hard maximum gives no actor-value gradient to M for that example.
On held-out fresh frontiers, approximately **12.5% of posterior hand mass**
under the dense fit has this property even though the teacher actor value is
more than 0.05 utility above CALL. Rank 16 reduces that to **10.2%**. Other
examples can still update those matrix entries, so this is not a claim that
the parameters can never learn. It suggests a useful future fitting experiment:
teach a lower bound on continuation value when the target clearly beats CALL,
while retaining the same explicit CALL/M game at inference. No such auxiliary
loss has been introduced into the present comparison.

All **nine checks** passed, including lossless export/reload and a complete
short-game committed-policy/gadget handoff against the actual N2 attacker.
This integration fixture is a software check, not a playing-strength result.

Full-opening leaf batches were swept through 8,192 / 16,384 / 32,768 / 65,536.
Selected: fixed M **8,192 leaves, 0.0582 s/update**; dynamic M **16,384 leaves,
0.1323 s/update**. Larger batches did not help. Peak allocated memory in these
opening checks was about 9.2–10.4 GiB. The same float32 arithmetic and all hands
are retained.

**Running now:** G0 N=2 has resumed. The finite study owner waits for that
256/seat panel to finish, then automatically builds and scores **dense,
rank16 and ranges**, in that order. Each receives 16 trajectories per seat
against ordinary D1 and N2, with integrated hands and hybrid action controls.
Existing openings are reused on retries; scores are saved after each game.
The initial study is finite, not an indefinite training run. No old evaluation
queue or unrelated experiment resumes afterward.

### First completed policy screen and precision top-up

All three policies completed construction and evaluation by **16:51 UTC**.
No failure caused the pause: the initial queue was deliberately finite.
The table below records the initial **16 trajectories per seat**; these are
exploratory nominal 95% intervals, not a resolved ranking.

| M model | Own D1 gap, pp [95% CI] | Minraise-two then D1 gap, pp [95% CI] |
|---|---:|---:|
| Dense refit | 2.38 [-2.41, 7.17] | -3.72 [-7.70, 0.26] |
| Rank 16 | 5.54 [1.55, 9.53] | -3.10 [-9.60, 3.39] |
| Two range experts | -0.41 [-4.88, 4.06] | -2.40 [-7.88, 3.08] |

Gap is 100 minus the sum of the two defender win percentages; lower is better
against this attacker. Negative estimates are possible because these are
restricted attackers, and do not establish negative true exploitability.

**Interpretation:** the range-conditioned model is the promising ordinary-D1
candidate. Rank 16 improved frontier prediction error but currently has the
worst ordinary-D1 score; predictive fit alone has not selected a better policy.
The minraise-two panel does not distinguish these models yet. With only 16
trajectories and overlapping intervals, neither a range-model improvement nor
a low-rank regression is established. A claim about improvement over the older
projected-M policy also requires its matching comparison.

**Next:** extend all three frozen models to **64 trajectories per seat** on
both attackers, retaining the existing games, seeds, openings and scorer.
No model fitting or opening solve is repeated. The initial scoring took
approximately 15.0 minutes total; a further 48 trajectories per seat projects
to roughly **45 minutes**, with variation from later-search workload. This is
still a finite screen. At launch the VM had 2.43 GiB free; this stage writes
small game records rather than new policy exports.

The separately requested G0 N=2 endpoint also finished at 256 per seat:
P1 **50.465% [49.000, 51.931]**, P2 **46.500% [45.398, 47.602]**;
gap **3.035 pp [1.201, 4.869]**. Its P2 weakness remains visible at higher
precision. No other old evaluation queue resumes.

### 17:41 UTC — precision screen complete: no demonstrated improvement

All three models finished **64 trajectories per seat per attacker** without
failure. The finite queue has ended; no additional experiment automatically
starts. The live tables below contain the complete scores and intervals.

| Model | Own D1 gap, pp [95% CI] | N2 gap, pp [95% CI] |
|---|---:|---:|
| Dense refit | 0.27 [-1.74, 2.27] | 0.16 [-2.58, 2.90] |
| Rank 16 | 3.45 [1.13, 5.77] | -1.26 [-4.44, 1.91] |
| Range-conditioned | 1.54 [-0.61, 3.68] | -0.74 [-4.16, 2.67] |

The initial 16-trajectory ordinary-D1 lead for range conditioning **did not
persist in the point estimates**: dense is now best. No consistent improvement
over dense has been demonstrated, and the present intervals do not establish
small differences between models. Rank 16 still looks weaker against ordinary
D1, particularly as P1 (46.98% [44.95, 49.02]), despite its better held-out
frontier fit. These are exploratory comparisons, not a definitive ranking of
all possible low-rank or range-conditioned methods.

Seat-specific results matter. Against N2, P2 wins only **45.68%** with dense,
**47.10%** with rank16 and **47.48%** with ranges. P1 wins 53–54%, offsetting
those weaknesses in the summed gap. A near-zero gap against this restricted
attacker must not be read as evidence of equilibrium. Range conditioning's
P2 N2 advantage is uncertain and comes alongside worse ordinary-D1 point
estimates and roughly twice the search cost.

**Decision:** retain dense M as the working default. The experiment establishes
that range-dependent expert mixing is feasible and can improve some predictive
metrics, but not yet that it improves play. The next informative cheap test
would address the inactive CALL/M fitting gradient identified above, with the
same fixed inference structure, rather than automatically scaling up these
three models or treating the initial range-model lead as confirmed. No new
fit or evaluation was launched during this results review.

<!-- LIVE_M_STRUCTURE -->

## Live study results

Last mirrored: 2026-11-26T19:17:01Z. Stage: **complete**.

All three frozen policies scored to 64/seat. Finite top-up complete; no old queue resumes.

| Model | Selected fit update | Expanded RMSE | Frontier RMSE | Historical RMSE |
|---|---:|---:|---:|---:|
| dense | 20,000 | 0.3215 | 0.2560 | 0.2698 |
| rank16 | 8,000 | 0.3210 | 0.2385 | 0.2692 |
| rank64 | 2,000 | 0.3226 | 0.2440 | 0.2723 |
| features | 1,000 | 0.3545 | 0.2578 | 0.2755 |
| ranges | 20,000 | 0.3122 | 0.2539 | 0.2554 |

Actual defender win percentages, with nominal 95% CIs. Initial small panels are exploratory.

| Model / attacker | Games P1 / P2 | P1 win % [CI] | P2 win % [CI] | Gap pp [CI] |
|---|---:|---:|---:|---:|
| dense / N=0 | 64 / 64 | 49.162 [47.520, 50.803] | 50.573 [49.427, 51.718] | 0.265 [-1.736, 2.267] |
| dense / N=2 | 64 / 64 | 54.160 [52.671, 55.648] | 45.679 [43.379, 47.980] | 0.161 [-2.579, 2.902] |
| ranges / N=0 | 64 / 64 | 48.635 [46.874, 50.395] | 49.829 [48.599, 51.060] | 1.536 [-0.612, 3.684] |
| ranges / N=2 | 64 / 64 | 53.265 [51.224, 55.307] | 47.478 [44.737, 50.220] | -0.744 [-4.162, 2.675] |
| rank16 / N=0 | 64 / 64 | 46.982 [44.947, 49.018] | 49.566 [48.459, 50.673] | 3.451 [1.134, 5.769] |
| rank16 / N=2 | 64 / 64 | 54.167 [52.284, 56.050] | 47.096 [44.538, 49.653] | -1.263 [-4.439, 1.913] |
