# 5v5: substantially more ordinary data from cheaper dense solves

## Question

Can many more visited public-belief states improve the half-mixture correction
network more than a small number of expensive search labels?

This is a data-budget experiment. Short solves produce approximate targets;
their values need not equal those of a well-converged solve. We will judge the
resulting policy with the existing, stronger evaluation search budget.

## Starting point and recipe

The previous current-belief learner completed round 5. Its network, persistent
Adam state and ordinary replay initialize this branch. Its unfinished round 6
was stopped; the completed checkpoint, scores and logs remain intact. Previous
extra-query records are not carried into this branch. No fixed opponent supplies
training targets or search proposals.

| Component | This run |
|---|---|
| Initial self-play trajectories per cycle | **65,536**, previously 4,096 |
| Shared four-ply opening | **512** alternating CFR+ updates |
| Ordinary local solves | **32** updates; all legal actions retained |
| Terminal solves, last 12 remaining raises | At least **128** updates |
| Strong refinements | Independent **2%** of ordinary PBSs re-solved at **512** updates |
| Refinement storage | Replace the weak target at that same PBS; no duplicate conflicting labels |
| Depth | Four-ply opening, two-ply middle, four-ply at ≤20 raises, terminal at ≤12 |
| Exploration and belief handoff | Existing 25% action exploration; linearly sampled private iterate and matching average-policy beliefs |
| Fitting | Every approximately **8,192** new labels, plus end of cycle |
| Fitting budget | Up to **8,000** Adam updates, batch 1,024, LR 1e-4, held-out early stopping |
| Replay | **200,000** ordinary PBSs; half recent / half reservoir retention |
| Loss weights | Equal PBS row weight; posterior hand weights with 10% counterfactual floor |
| Validation | Whole public histories held out by stable hash |
| Evaluation | **512 updates**, 64 public trajectories per seat, versus hybrid152k |
| Scoring | Compatible hands integrated; independent 4,096-rollout action controls, fixed unit coefficient |
| Evaluation cadence | After fitting, at least two training hours between scores and approximately six times the preceding evaluation cost |
| Duration | Indefinite, resumable; explicit pause and disk guard |

A frozen **teacher network** supplies leaf predictions for an entire collection
cycle. A separate **student network** fits during that cycle. The student becomes
the next cycle's teacher. This permits frequent fitting without changing targets
halfway through the same collection. Random states are preserved around fitting
and evaluation so their internal sampling cannot perturb collection.

We play a retained four-ply block to its end. We do not re-solve its second own
decision. We label ordinary nonterminal handoffs, particularly ply 4, rather
than adding a separate expensive extra-query pass. Refinement changes only the
target on its selected PBS; already sampled descendants still follow the cheap
collection policy.

## Finite timing and target-quality screen

Frozen source: round-5 checkpoint of `artifacts/pbs_current_half_20261116`.
Four ordinary saved PBSs at each listed latest claim; values include both seats.
RMSE uses the same posterior-plus-floor hand weights as fitting. The 512-update
result is a **reference search result, not ground truth**. Times include graph
setup for these small groups; production reuses graphs within public groups.

| Latest claim | Depth | 16-update RMSE | 32-update RMSE | 64-update RMSE | 32-update time | 512-update time |
|---:|---:|---:|---:|---:|---:|---:|
| 20 | 2 | 0.20398 | 0.15685 | 0.09752 | 1.00 s | 9.19 s |
| 36 | 2 | 0.12024 | 0.06250 | 0.04017 | 0.48 s | 3.93 s |
| 49 | 4 | 0.10000 | 0.04398 | 0.02478 | 2.93 s | 25.32 s |
| 60 | Terminal | 0.02224 | 0.00945 | 0.00554 | 0.27 s | 1.82 s |

**Choice: 32 local updates.** Sixteen saves only about 30–35% in these measured
small solves while noticeably worsening target agreement. Thirty-two is still
roughly 8–9× faster than 512 on the nonterminal cases. Early target error remains
material; larger data does not eliminate systematic short-search bias.

Batch sweep: 1, 4, 16, 32, 64 and 128. The smallest batch within 5% of peak
throughput was **4 at claim 20**, **16 at claim 36**, and **64 at claim 49**.
These agree with the previous run's tuning. The 128-row four-ply case encountered
allocator pressure during setup; it was not selected. Increasing batches alone
is not the source of the expected speedup.

The nominal nonterminal search-update budget per unrefined/refined mixture is
`0.98 × 32 + 0.02 × (32 + 512) = 42.24` updates per label (the initial weak solve
is also paid on refined rows). This is about 12× fewer updates than 512. Whole
cycle speedup will be smaller due to the shared opening, terminal solving,
sampling, fitting and checkpointing. No claim of 100× end-to-end speedup.

## Validation and operation

Eight local tests passed: existing direct-backup / sampling numerical checks,
plus new checks for refinement replacement, public-history holdout, replay
retention, interrupted collection resume, and separate training/evaluation
budgets. Full GPU collection → fit → score → checkpoint reload smoke passed:
six new ordinary targets, two strong refinements, a student fit and both-seat
controlled scoring. The frozen teacher's parameters were verified bit-for-bit
unchanged by student fitting. Smoke scores use tiny budgets and sample counts
and are deliberately not reported as playing-strength evidence.

Production started at **16:33 UTC**, supervisor 41864, on GPU B. The shared
512-update opening is the first stage. A completed cycle is not required for
student fitting: the first fit happens after about 8,192 ordinary labels.
The dashboard was checked with both empty and live state and all three x-axis
choices; no missing-field rendering errors.

Checkpoints retain both networks, Adam, replay, pending CPU PBSs, collection
position and all random streams. Only one rolling resumable checkpoint is
written; compact policy weights are retained per fit. The old run is preserved.

- New run: `artifacts/pbs_dense_data_20261116` on GPU B, instance 58333403.
- Dashboard: <http://localhost:18810>.
- Code: `scripts/pbs_dense_collection.py`, `scripts/run_pbs_dense_data.py`.
- Timings: `probe.json`, `batch_tuning.json`; all later events in `events.jsonl`.
- New scores are fixed-opponent win rates, **not exploitability**.

## Results

The learner appends fits, cycle summaries and scored evaluations below. A lower
RMSE against cheap teachers is not sufficient evidence of a better policy;
the controlled match scores are the main outcome.

### Fit 1 (collection cycle 1)

New PBSs: 9,270; replay: 19,729. Held-out weighted target RMSE 0.18368 → 0.09574; selected step 7800. Fit 1.01 min. These are prediction errors against the search teachers, not equilibrium errors.

### Fit 2 (collection cycle 1)

New PBSs: 17,712; replay: 28,171. Held-out weighted target RMSE 0.12123 → 0.09166; selected step 6800. Fit 0.98 min. These are prediction errors against the search teachers, not equilibrium errors.

### Fit 3 (collection cycle 1)

New PBSs: 26,230; replay: 36,689. Held-out weighted target RMSE 0.09741 → 0.08925; selected step 1800. Fit 0.34 min. These are prediction errors against the search teachers, not equilibrium errors.

### Fit 4 (collection cycle 1)

New PBSs: 34,777; replay: 45,236. Held-out weighted target RMSE 0.09046 → 0.08498; selected step 5600. Fit 0.82 min. These are prediction errors against the search teachers, not equilibrium errors.

### Fit 5 (collection cycle 1)

New PBSs: 35,334; replay: 45,793. Held-out weighted target RMSE 0.08453 → 0.08453; selected step 0. Fit 0.14 min. These are prediction errors against the search teachers, not equilibrium errors.

### Collection cycle 1 complete

65,536 initial trajectories; 35,334 nonterminal PBS labels, 718 refined. Opening 30.98 min; all collection 109.07 min. Fallbacks 11106; impossible joints filtered 4.

### Fit 6 (collection cycle 2)

New PBSs: 43,882; replay: 54,341. Held-out weighted target RMSE 0.09486 → 0.08136; selected step 5400. Fit 0.80 min. These are prediction errors against the search teachers, not equilibrium errors.

### Evaluation of fit 6

P1 **51.701% [50.821, 52.580]**; P2 **49.266% [48.714, 49.818]** versus hybrid152k. 64 independent public trajectories/seat; fixed unit rollout controls; 512 search updates. Not exploitability.

### Fit 7 (collection cycle 2)

New PBSs: 52,143; replay: 62,602. Held-out weighted target RMSE 0.08891 → 0.08055; selected step 6200. Fit 0.90 min. These are prediction errors against the search teachers, not equilibrium errors.

### Fit 8 (collection cycle 2)

New PBSs: 60,795; replay: 71,254. Held-out weighted target RMSE 0.08377 → 0.07990; selected step 2400. Fit 0.43 min. These are prediction errors against the search teachers, not equilibrium errors.

### Fit 9 (collection cycle 2)

New PBSs: 67,479; replay: 77,938. Held-out weighted target RMSE 0.08011 → 0.07803; selected step 6600. Fit 0.91 min. These are prediction errors against the search teachers, not equilibrium errors.

### Collection cycle 2 complete

65,536 initial trajectories; 32,145 nonterminal PBS labels, 626 refined. Opening 31.11 min; all collection 100.19 min. Fallbacks 11913; impossible joints filtered 2.

### Fit 10 (collection cycle 3)

New PBSs: 75,850; replay: 86,309. Held-out weighted target RMSE 0.08031 → 0.07641; selected step 4600. Fit 0.65 min. These are prediction errors against the search teachers, not equilibrium errors.

### Fit 11 (collection cycle 3)

New PBSs: 84,432; replay: 94,891. Held-out weighted target RMSE 0.07751 → 0.07529; selected step 2400. Fit 0.44 min. These are prediction errors against the search teachers, not equilibrium errors.

### Fit 12 (collection cycle 3)

New PBSs: 93,182; replay: 103,641. Held-out weighted target RMSE 0.07648 → 0.07461; selected step 3200. Fit 0.54 min. These are prediction errors against the search teachers, not equilibrium errors.

### Fit 13 (collection cycle 3)

New PBSs: 97,070; replay: 107,529. Held-out weighted target RMSE 0.07387 → 0.07318; selected step 5000. Fit 0.75 min. These are prediction errors against the search teachers, not equilibrium errors.

### Collection cycle 3 complete

65,536 initial trajectories; 29,591 nonterminal PBS labels, 594 refined. Opening 33.50 min; all collection 103.38 min. Fallbacks 11794; impossible joints filtered 3.

### Fit 14 (collection cycle 4)

New PBSs: 105,367; replay: 115,826. Held-out weighted target RMSE 0.07377 → 0.07248; selected step 2200. Fit 0.38 min. These are prediction errors against the search teachers, not equilibrium errors.

### Evaluation of fit 14

P1 **51.250% [50.197, 52.303]**; P2 **49.548% [49.050, 50.045]** versus hybrid152k. 64 independent public trajectories/seat; fixed unit rollout controls; 512 search updates. Not exploitability.

### Fit 15 (collection cycle 4)

New PBSs: 113,668; replay: 124,127. Held-out weighted target RMSE 0.07319 → 0.07159; selected step 5600. Fit 0.76 min. These are prediction errors against the search teachers, not equilibrium errors.

### Fit 16 (collection cycle 4)

New PBSs: 123,112; replay: 133,571. Held-out weighted target RMSE 0.07241 → 0.07108; selected step 3600. Fit 0.54 min. These are prediction errors against the search teachers, not equilibrium errors.

### Fit 17 (collection cycle 4)

New PBSs: 125,509; replay: 135,968. Held-out weighted target RMSE 0.07079 → 0.07060; selected step 1600. Fit 0.31 min. These are prediction errors against the search teachers, not equilibrium errors.

### Collection cycle 4 complete

65,536 initial trajectories; 28,439 nonterminal PBS labels, 590 refined. Opening 33.13 min; all collection 99.77 min. Fallbacks 11894; impossible joints filtered 3.

### Fit 18 (collection cycle 5)

New PBSs: 134,184; replay: 144,643. Held-out weighted target RMSE 0.07106 → 0.06989; selected step 5000. Fit 0.77 min. These are prediction errors against the search teachers, not equilibrium errors.
