# Protected early-query supervision and complete terminal teachers

## Question and scope

Can we spend the existing query-labelling budget on the PBSs used by early
search, instead of allowing numerous cheaper later queries to dominate?
The user approved testing this change and solving completely when **at most
12 legal raises remain**. This is a finite GPU B experiment, starting from
frozen B12. It does not resume or overwrite the production learner.

Prior evidence: [numerical audit and terminal timing](2026-11-14_14-56-03_pbs_numerical_audit_terminal_solves_and_supervision.md).
Only 2.25% of retained extra-query labels were at public plies 1–4, versus
80.6% of ordinary nonopening labels. Those are replay statistics, not estimates
of actual game visitation.

## Numerical status: partly fixed, not fully resolved

Concrete fixes for cancellation, regret subtraction and uniform-strategy dtype
exist behind explicit options. Exact CALL-only tests agree closely, including
at 512 updates. Long **neural-backed** searches remain sensitive to implementation
and batch shape, even in float64: changing beliefs feed back through learned
values and can amplify small differences. We have not established that all
numerical issues are solved.

This pilot retains B12's float32/high-matmul neural-search arithmetic so that
the supervision change is identifiable. Complete terminal teachers use the
separately tested terminal engine, with no neural leaves. Neither a successful
fit nor a small terminal local gap certifies the whole learned policy.

## What changes

### Capture and provenance

Capture retains the **actual normalized likelihood factors queried by the
value service**, derived from the corresponding CFR-AVG average policy. It
does not substitute the sampled playing policy's beliefs. We retain:

- Full queried and source public histories, and both public ply counts.
- Source solve update budget, capture iteration and alternating half-step.
- Uniform-legal versus joint-reach sampling provenance.
- The queried player to act and global P1/P2 factors.

Capture uses separate RNG streams. Tests check unchanged search outputs and
unchanged trajectory RNG state. Sampling still includes both reach-weighted
branches and uniformly legal alternatives.

### Protected allocation

Three strata are defined by **the source solve's public ply**, not its latest
claim: opening; other searches at plies 1–4; searches after ply 4.

| Allocation | Opening-source queries | Other early-source queries | Later-source queries |
|---|---:|---:|---:|
| Query reservoir | 50% | 30% | 20% |
| Teacher wall-time budget | 50% | 30% | 20% |
| Query fitting weight | 50% | 30% | 20% |

Uniform/reach examples have separate reservoir protection and balanced fitting
weight within each query stratum. Labelling interleaves them within a public
key before batching. Each teacher allocation may overrun by one batch; actual
cost is logged. Unused quota is reported rather than automatically filled by
cheap late examples. These percentages are starting choices, not an optimum.

Replay also reserves half its capacity/weight for ordinary self-play labels.
Ordinary rows reserve 5%/60%/35% for opening, plies 1–4 and later. Within each
bucket, retention combines recent rows with a random reservoir. Fitting weights
are normalized separately for training and held-out rows. A **whole public
history** is held out, so nearby iterations and both alternating phases cannot
leak across the split merely because their numerical beliefs differ slightly.

### Teacher dispatch

| Raises remaining at query | Teacher |
|---|---|
| 0–12 | Complete terminal tree, 512 alternating CFR+ updates, exact local BR check |
| 13–24 | Full four-ply CFR-AVG, frozen B12 neural frontier |
| More than 24 | Existing selective 2+2 tree, frozen B12 frontier, increased update budget |

The 512-update neural teachers in this first smoke are stronger in iteration
budget than the 128-update collecting searches. The old claim-based update cap
does not override the requested teacher budget. Full terminal means exact game
structure and payoffs; the equilibrium remains a finite-iteration approximation,
with its measured local gap saved per PBS.

The cutoff changes **query teachers** in this pilot. It does not silently change
B12's deployed playing policy. No restricted-action terminal approximation is
introduced.

## First GPU pilot

- GPU B: Vast 58333403, RTX 5090. Healthy, idle and 75 GiB free before launch.
- Original B12 remains paused; GPU A remains stopped with its disk retained.
- 512 collection episodes; shared four-ply opening and later searches capped
  at 128 updates; 16 query-capture times per search.
- 180 seconds nominal extra teacher budget, at most 2,048 labels, 512 updates
  per teacher. Timed batches, source counts and terminal gaps are logged.
- 1,000 fitting steps, batch 1,024, persistent B12 Adam, learning rate 1e-4,
  the existing belief-weighted loss with its counterfactual coverage floor.
- Fits a **copy** of B12 on this fresh labelled pool. This checks learnability,
  not long-run replay quality, forgetting, or whole-game strength.
- Stores initial/final held-out RMSE by ordinary/query source and source ply.

Six correctness tests passed on GPU B's environment before collection started
at 16:14:25 UTC. Three new tests cover capture invariance/provenance, protected
retention and weights/resume, and public-history holdout. Three terminal tests
cover reference parity, complete-tree requirement and invalid beliefs.

## Files and monitoring

Remote artifacts: `artifacts/pbs_query_revamp_20261114/`.

- `runner_status.json`, `runner.log`, `tests.log`: finite job status and gate.
- `smoke/status.json`, `smoke/events.jsonl`: live collection/teacher/fit progress.
- `smoke/captured.pt`: ordinary records and retained queries with provenance.
- `smoke/targets.pt`: teacher labels, exact local gaps and protected replay.
- `smoke/results.json`, `smoke/fitted.pt`: final measurements and candidate model.
- `previous_sources.tar.gz`: source files before the optional capture hooks.

Implementation: `scripts/pbs_protected_supervision.py` and
`scripts/probe_pbs_protected_supervision.py`; optional hooks in broad collection
and broad search leave historical capture paths unchanged.

## Results

**Complete. Eight correctness tests now pass**, including an additional terminal
dispatch test and a precision-scope regression. The first collection/label/fit
pass took **433.9 seconds (7.23 minutes)**. A terminal-precision integration bug
was then fixed, all 631 terminal labels were recomputed, and fitting restarted
from B12 using the corrected data. Original artifacts remain available.

![Protected query allocation, held-out fit and terminal gaps](../../figures/pbs_protected_supervision_20261114.png)

### Coverage and cost

| Stage | Measurement |
|---|---:|
| Collection | 231.5 s; 512 episodes; 221 ordinary labels |
| Query capture | 15,680 observations; 8,546 retained |
| Extra teachers | 190.9 s; 813 labelled PBSs |
| Opening-source query labels | 274 (33.70% of extra labels), all at public ply 4 |
| Other early-source query labels | 372 (45.76%) |
| Later-source query labels | 167 (20.54%) |
| Uniform / reach-sampled labels | 376 / 437 |
| Alternating phase 0 / phase 1 labels | 426 / 387 |
| Complete terminal / selective neural teachers | 631 / 182 |
| Fitting, 1,000 steps | 7.66 s on corrected data |

Teacher allocations used 91.0 / 57.9 / 42.0 seconds against requested
90 / 54 / 36 seconds. Overrun is bounded by a final batch per stratum.
The old 2.25% early-query replay statistic and this 33.70% fresh-label statistic
have different sampling budgets and denominators; this is **not** a controlled
15x effectiveness claim. The direct checks demonstrate that early capacity,
labelling time and fitting weight are protected.

The smoke's random teacher-key order did not visit the full-four-ply tier.
A separate check used **eight real captured PBSs with 20 raises remaining**:
512 full-four-ply updates took **11.84 seconds total**, producing finite bounded
values. This validates the tier and measures its cost; it does not prove those
neural-backed values are accurate.

### Numerical issue found and fixed during integration

The original terminal benchmark ran with PyTorch `highest` float32 matrix
precision. The learner uses `high`, which can select reduced-precision kernels.
The new terminal teacher initially inherited that setting. Some reported local
gaps became negative, which is impossible for a valid exact best-response gap.

We isolated this on an **identical frozen policy and PBS**, repeating the row
to match the original 87-row batch shape:

| Scoring arithmetic | Reported gap |
|---|---:|
| `high`, batch 87 | **−0.01703799%** |
| `highest`, batch 87 | **+0.00068247%** |
| float64, independently scored normalized policy | **+0.00068217%** |

At batch 1, both float32 settings happened to choose a path giving +0.00068545%.
This is why a single-row precision check would have missed the issue.

`TerminalEngine.run()` and graph preparation now scope matrix precision to
`highest`, including scoring, and restore the caller's setting even on failure.
All terminal labels were regenerated. Comparing against the original labels:
hand-weighted RMS change was **0.000208**, maximum per-PBS weighted RMS **0.002408**.
The largest individual hand-value change was **0.296**: aggregate error being
small does not imply every counterfactual hand row was unchanged.

Corrected complete-terminal local gaps, 631 PBSs at 512 updates:

| Quantile | Gap |
|---|---:|
| Minimum | 0.000608% |
| Median | 0.001204% |
| 90th | 0.003751% |
| 99th | 0.011023% |
| Maximum | 0.018433% |

Three previously failing PBSs were independently rescored in float64; maximum
conditional-value disagreement was 5.52e−7. The 12-raise batches still took
about 20.3 seconds for 32 PBSs, comparable to 20.5 seconds before the correction.
This fixes the precision inheritance issue. It does **not** resolve the distinct
long neural-backed feedback sensitivity described in the earlier audit.

### Fitting: useful but mixed

The corrected-data fit's protected, belief-weighted held-out RMSE fell from
**0.13675 to 0.12230**, a **10.57%** reduction. Whole public histories, including
both phases and nearby iterations, were held out.

| Held-out population | Rows | Frozen B12 RMSE | After refit |
|---|---:|---:|---:|
| Ordinary labels, source plies 1–4 | 31 | 0.16112 | 0.14116 |
| Ordinary labels, later source | 3 | 0.17564 | 0.15337 |
| Opening-frontier queries | 33 | **0.07930** | **0.08310** |
| Other early-source queries | 54 | 0.14673 | 0.13142 |
| Later-source queries | 23 | 0.05915 | 0.06498 |

Training query RMSE became about 0.027 / 0.031 / 0.046 across the three strata;
the larger held-out errors warn against treating repeated fitting of this tiny
pool as a substitute for diverse new queries. These small groups have no
playing-strength confidence interval.

The independent CALL audit also remains a warning: mean hand-weighted shortfall
below immediate CALL on held-out opening-frontier queries increased from
0.00647 to 0.00958 utility units. Other early queries increased from 0.00886 to
0.01270. Lower total RMSE did not automatically fix this obvious value-consistency
condition. We did not clip targets or change the output head to hide it.

### Interpretation and next use

1. The revamp works mechanically: actual query beliefs/provenance are retained,
   early-source budget survives, the terminal tier is affordable, and the data
   can train the existing network. It is ready for a larger learning comparison.
2. This short warm fit does not establish improved opening-frontier accuracy or
   playing strength. A real continuation run should retain historical replay,
   collect with its intended stronger search budget, and judge held-out early
   queries and actual play together. The pilot used 128-update collection to
   validate the path quickly, not as the proposed long-run search recipe.
3. Keep the tested full-precision terminal boundary. Keep the neural numerical
   sensitivity gate and CALL-consistency diagnostic visible; neither is solved
   merely by protecting the data allocation.

### Final artifact/status notes

- `repair/refined/targets.pt` and `fitted.pt` contain the corrected data/model.
- `repair/refined/results.json`, `audit.json`, `precision_checks.json`, and
  top-level `teacher_paths.json` contain the final measurements.
- The initial repair process completed relabelling but hit a duplicate logging
  keyword during fitting. It resumed from saved corrected targets after that
  logging fix; no collection or terminal relabelling was repeated on resume.
- A path-type error in the separate teacher-path report writer was fixed and
  the finite check rerun successfully. Both issues were orchestration errors,
  not CUDA faults or changes to historical policies.
- Both production learners remain paused; GPU A remains stopped. All finite
  pilot jobs have completed. No indefinite run, production promotion or new
  whole-game score was launched in this test.
- Compact logs/results archive downloaded to the laptop and SHA-256 verified:
  `artifacts/pbs_query_revamp_20261114/results_summary.tar.gz`, **10,517 bytes**,
  hash `d6c010115345e34ed647444e513d73a1a0c43871bb00729e0aa503d7e1bcf3e8`.
  Final GPU B check: idle, 2 MiB device memory, approximately 75 GiB disk free.
