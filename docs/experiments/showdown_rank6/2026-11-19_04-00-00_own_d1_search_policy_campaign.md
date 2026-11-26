# Own-D1 for HALF0, GSG and A011

## Question and scope

The completed GSG comparison used **D1(N006)**, not GSG's own responder.
It therefore demonstrated repair of an old attack, not low exploitability.
Tonight's task is to construct and independently score own-D1 attackers for
HALF0, GSG and A011. No new learning or policy changes are scheduled.

The GSG comparison finished 256 public trajectories in 10.22 hours. About
8.27 hours (81%) were spent querying the frozen attacker's target model.
Only 56 of 2,769 completed block queries repeated a previously queried
seat/root; eliminating those alone saves at most about 12 minutes.

## Policy contracts

| Policy | Opening | Later play | Canonical CFR updates |
|---|---|---|---|
| HALF0 | Full four ply | Existing two/four-ply schedule and complete late tails | 512 |
| GSG | Full four ply, three growth passes, about twice the base edges | Same growth at every block; existing hand compression and complete-tail cutoff | 512 final updates; 32 per growth pass |
| A011 | Archived four-ply opening | Archived two/three/four-ply schedule and learned values | 4096/2048/512 by the archived schedule |

All play a privately sampled **pre-update** iterate, with probability
proportional to its iteration number. That policy is retained for the whole
block. Its matching average-policy beliefs determine subsequent solves.
The attacker never receives scoring hands, scoring draws, or the true scoring
joint distribution. A011's archived numerical precision is retained.

## Attacker and scoring

- Pure D1 actions: exact CALL; raise, model the defender's response, then CALL.
- Integrate every current-block CFR iterate through own-realization moments.
- Approximate earlier private block draws with eight independent construction
  particles, weighted separately for each defender hand.
- Follow each particle's actual block boundary: GSG boundaries can differ;
  A011 can hand off after an odd number of plies.
- Score fresh, independently drawn whole-block policies with exact compatible
  hand integration and action control variates. These are public-trajectory
  samples, not eight sampled deals.
- Report both seat win rates, sampling CIs, and 1 minus their sum. The gap is
  an approximate-D1 diagnostic, not certified exploitability. CIs do not cover
  finite construction-particle error.

## Execution plan

Validate against explicitly enumerated small mixtures and the deployed solver;
benchmark canonical GPU query paths; then run complete small cohorts for all
three targets before increasing precision. Save every finished trajectory and
persist query caches. Prefer a useful result for all three over exhausting the
night on the first target. Dashboard and log must distinguish setup, attacker
construction, scoring and completion.

## Engineering log

### 19 November, initial inspection

VM 61054688 is reachable through ssh7.vast.ai:25136. CUDA is usable; no research
worker is running. There are about 47 GiB free on disk and a 171 GiB container
memory limit. Existing policies, results and archives are preserved.

The previous block-response service assumes even, globally determined block
boundaries. Reusing that assumption for GSG or A011 would model the wrong
policy. The new service will explicitly track boundaries per hidden-state
particle and reuse the actual deployed engines.

Further checks, measured timings and launch details are appended below.

### Validation and GPU tuning

Thirteen CPU/CUDA tests passed, including explicit hidden-iterate enumeration,
odd block handoffs, omitted-hand realization moments, and interrupted/resumed
whole-game equivalence. Direct GPU comparisons with the deployed HALF0 and
archived A011 engines produced **identical sampled policies and belief rows**;
maximum realization-moment discrepancy was 5.96e-8. GSG's canonical growth
recipe and selected iterate 247 matched the deployed policy and beliefs exactly.

The 38-case timing sweep used full canonical budgets. Times include engine and
graph setup; latest claims below use the code's zero-based indexing.

| Target / query | 1 PBS, seconds/PBS | Batch 8 | Batch 32 |
|---|---:|---:|---:|
| HALF0, latest 35, two ply | 1.760 | 1.045 | 0.995 |
| HALF0, latest 50, four ply | 10.479 | 2.346 | 1.764 |
| HALF0, latest 51, four ply, P2 acting | 9.575 | 1.948 | 1.401 |
| A011, latest 35, two ply, 2048 updates | 1.749 | 0.405 | 0.263 |
| A011, latest 50, three ply, 512 updates | 3.443 | 0.579 | 0.239 |
| A011, latest 51, three ply, P2 acting | 3.232 | 0.539 | 0.211 |

Batch 32 is a throughput measurement, not a claim every query provides 32
distinct inputs. Many queries supply at most eight past-state particles.
The initial sweep supplies candidate batch caps by depth and latest-claim
region. Production also applies the numerical gate below: A011 uses one distinct
PBS per solve where its learned continuation can affect play. Requested rows
are unioned and identical inputs are reused where allowed.

GSG took **37.45 seconds** at latest 35 (115,829 edges, 239x236 retained hands)
and **9.35 seconds** at latest 50 (11,428 edges, 233x237 hands), including growth
and all 512 final updates. Different GSG particles can produce different trees
and supports; blindly putting them in one union tree would change the target.
Identical public inputs are shared. No reduced-update substitute is used.

### Memory, scheduling and estimator choices

- Opening moments and eight construction draws are shared across both seats.
  These banks remain in RAM, avoiding another set of large disk artifacts.
- A separate streamed opening pass generates independent scoring prefixes.
  Prefixes stop before the first possible descendant query and retain only
  the actually surviving subtree. Later sampled policies are moved to CPU
  before constructing an attacker query, avoiding overlapping GPU workspaces.
- GSG's opening uses its original raw-sum belief normalization; later blocks
  use its original normalized averages. This detail is preserved explicitly.
- The queue rotates after complete 4/8/16/32/64-trajectory cohorts per seat.
  This obtains some evidence for all three policies before heavily extending one.
- The primary control coefficient is fixed in advance at 1 for the one-reply
  baseline. Raw estimates and an independent hybrid4096 control estimate are
  also saved. No coefficient is selected using the confirmation outcomes.
- Each completed game and query cache is saved. Restarting may require replaying
  shared opening setup, but completed scores are retained. A failed target is
  logged explicitly; remaining targets are attempted.

### Full-size workflow gate and allocation fix

The first 69-claim smoke passed HALF0 and A011 but caught a GSG CUDA allocation
failure while lifting the two-million-edge policy to full hand rows. Advanced
indexing materialized a 6.83 GiB temporary, exceeding the remaining VRAM.
The export now processes 8,192-edge chunks and writes them directly to CPU
storage. Realization moments use the same bounded export. No arithmetic or
policy approximation was introduced by this change.

The second full-size gate completed all six seat/policy games and explicit
off-path boundary queries for both seats. Its four-update policies are only
workflow checks, not strength results. Full-budget query benchmarks and the
deployed-policy parity checks are separate. The canonical production budgets
remain unchanged.

The hybrid control model is loaded once and shared read-only across targets;
each target retains its separate auxiliary RNG and scoring state. Failed smoke
logs remain under `artifacts/pbs_own_d1_20261119/`; no artifacts were deleted.

## Live results

The dashboard is at **http://localhost:18810**. Completed cohorts are appended
below. This figure updates from completed scores once production begins:

![Own-D1 scores by independent public trajectory count](../../figures/pbs_own_d1_20261119.png)

The hidden local sync transfers only this report, the figure and small JSON
summaries. Opening banks and query databases remain on the VM.


### Full-budget numerical gate: A011 batching restriction

The short trace checks established adapter correctness at a fixed batch shape.
A separate full-budget batch8-versus-batch1 check caught a different problem:
A011's archived CFR-AVG calculation amplifies changed floating-point arithmetic.
At two saved-PBS groups, mean root action total variation was **2.87%** (latest
35, 2048 updates) and **4.65%** (latest 50, 512 updates); maximum per-PBS mean
hand variation was 6.40% and 22.86%. Individual later/off-path action rows could
change completely. These are policy-distribution differences, not win-rate losses.

The fast batched A011 path is therefore **not used** for this evaluation.
We retain its deployed single-PBS shape for the learned two/three/four-ply
regions. Repeating the full-budget single-PBS query with different observation
schedules produced identical moments, sampled policies and belief rows. Its
sampled policy and beliefs also matched the separate archived deployment API
bit for bit. This is a scheduling restriction, not a change to A011's numerical
recipe or a claim that its underlying numerical sensitivity has been repaired.

HALF0's corresponding mean root-action TV was 0.00011% (maximum 0.00056%).
Its maximum moment difference was 0.00345; individual sampled downstream rows
still showed differences. Batched HALF0 queries remain an approximation to the
single-PBS scoring implementation, alongside the finite past-state population.
This distinction should be revisited if apparent differences in strength are small.

All original timing results remain in `benchmarks_all_measured.json`.
`benchmarks.json` contains the accepted timing cases used for scheduling;
`batch_selection.json` records the reason and the exact deployment check.
The eight private-state particles, update budgets and independent scoring
draws have not been reduced. The brief checks paused and automatically resumed
the worker, preserving its in-memory opening work.


### Overnight launch receipt

Launched **2026-11-19T04:39:58Z** on the existing RTX 5090, instance 61054688.
Worker PID 82989; dashboard PID 83053 at
**http://localhost:18810**. These are launch receipts; consult live status.

Queue: HALF0, GSG, A011, rotating at 4/8/16/32/64 completed trajectories
**per seat**. The target is 384 scores overall, with no hard overnight deadline.
Both opening setup passes retain the full canonical update count, so setup can
take tens of minutes before the first whole-game score. A011's 4096-update
opening is substantially more expensive than a 512-update opening. No speed
estimate for a completed own-D1 campaign is available yet.

Finished scores, compact trajectory checkpoints and query databases are on the
VM under `artifacts/pbs_own_d1_20261119`. The small report/figure/JSON bundle is
copied to the laptop every three minutes. No new training, policy modification,
deletion or VM rental is queued. Further research directions are collected in
[Search directions after GSG](2026-11-19_04-00-01_search_directions_after_gsg.md).


### Prepared terminal-budget diagnostic: not launched

`scripts/run_pbs_terminal_budget_20261119.py` prepares a bounded comparison on
saved encountered PBSs: compressed complete solves at 128/512/2048 updates,
exact conditional best-response certificates, and canonical GSG timing. A
separate prefix check would use the same terminal reference continuation;
it would not measure deployed repeated GSG's whole-game exploitability.

The file passed a syntax check and was copied to the VM. **It has not run or
passed GPU validation.** Automatic approval review rejected launching it,
stating that it was deferred work outside the authorized overnight campaign.
The rejected command did not execute or pause the evaluator. Leave this for
scope confirmation at the morning review; no automatic terminal experiment
or policy change is queued.


### 19 November 06:03 UTC

HALF0 complete cohort, 4 trajectories per seat. Primary control: one-reply baseline, fixed coefficient 1.

| Policy | P1 wins [95% CI] | P2 wins [95% CI] |
|---|---|---|
| HALF0 | 19.014% [-15.351, 53.380] | 47.915% [46.289, 49.542] |

Small cohorts are exploratory; sampling intervals exclude construction-particle approximation.

```json
{
  "0": {
    "n": 4,
    "win_percent": 19.014158386508598,
    "ci95": [
      -15.351356384722223,
      53.37967315773942
    ],
    "se": 0.17533425903689195,
    "raw": {
      "n": 4,
      "win_percent": 20.20692375130742,
      "ci95": [
        -4.28393156115518,
        44.69777906377002
      ],
      "se": 0.12495334343093163
    },
    "hybrid_control": {
      "n": 4,
      "win_percent": 6.715594444922571,
      "ci95": [
        -49.12733321540508,
        62.55852210525021
      ],
      "se": 0.28491289622616145
    },
    "seconds": 1771.0968369962648
  },
  "1": {
    "n": 4,
    "win_percent": 47.91537926935614,
    "ci95": [
      46.28879041975961,
      49.541968118952674
    ],
    "se": 0.00829892270202314,
    "raw": {
      "n": 4,
      "win_percent": 50.62077733856892,
      "ci95": [
        35.28665481240748,
        65.95489986473038
      ],
      "se": 0.0782353190110278
    },
    "hybrid_control": {
      "n": 4,
      "win_percent": 47.10466211683661,
      "ci95": [
        44.701336107358316,
        49.50798812631489
      ],
      "se": 0.012261867395297407
    },
    "seconds": 0.0013358197174966335
  },
  "gap": {
    "percent": 33.070462344135265,
    "ci95": [
      -1.3335257499406268,
      67.47445043821116
    ]
  }
}
```


### 19 November 09:33 UTC

GSG complete cohort, 4 trajectories per seat. Primary control: one-reply baseline, fixed coefficient 1.

| Policy | P1 wins [95% CI] | P2 wins [95% CI] |
|---|---|---|
| GSG | 37.547% [16.075, 59.020] | 48.900% [47.627, 50.174] |

Small cohorts are exploratory; sampling intervals exclude construction-particle approximation.

```json
{
  "0": {
    "n": 4,
    "win_percent": 37.547233274259604,
    "ci95": [
      16.07450753117478,
      59.019959017344426
    ],
    "se": 0.10955472317900418,
    "raw": {
      "n": 4,
      "win_percent": 72.8059167385297,
      "ci95": [
        40.3464205286692,
        105.2654129483902
      ],
      "se": 0.16560967454010458
    },
    "hybrid_control": {
      "n": 4,
      "win_percent": 37.17581959695865,
      "ci95": [
        19.146115525418832,
        55.20552366849847
      ],
      "se": 0.09198828607928478
    },
    "seconds": 9934.64129520487
  },
  "1": {
    "n": 4,
    "win_percent": 48.90045004650427,
    "ci95": [
      47.62685658790796,
      50.17404350510057
    ],
    "se": 0.006497925809164832,
    "raw": {
      "n": 4,
      "win_percent": 58.22409174895697,
      "ci95": [
        49.257383072119005,
        67.19080042579495
      ],
      "se": 0.04574851365733659
    },
    "hybrid_control": {
      "n": 4,
      "win_percent": 50.21027411662491,
      "ci95": [
        47.59577903305933,
        52.82476920019049
      ],
      "se": 0.013339260630436637
    },
    "seconds": 0.01865031337365508
  },
  "gap": {
    "percent": 13.552316679236128,
    "ci95": [
      -7.9581456852858565,
      35.06277904375811
    ]
  }
}
```


### 19 November 11:32 UTC

A011 complete cohort, 4 trajectories per seat. Primary control: one-reply baseline, fixed coefficient 1.

| Policy | P1 wins [95% CI] | P2 wins [95% CI] |
|---|---|---|
| A011 | 49.559% [42.588, 56.529] | 47.680% [45.647, 49.712] |

Small cohorts are exploratory; sampling intervals exclude construction-particle approximation.

```json
{
  "0": {
    "n": 4,
    "win_percent": 49.55858547400725,
    "ci95": [
      42.58795914046722,
      56.5292118075473
    ],
    "se": 0.03556442006908183,
    "raw": {
      "n": 4,
      "win_percent": 40.05748573685447,
      "ci95": [
        13.79450927993558,
        66.32046219377337
      ],
      "se": 0.1339947778414229
    },
    "hybrid_control": {
      "n": 4,
      "win_percent": 53.917763600383964,
      "ci95": [
        34.86628654098746,
        72.96924065978047
      ],
      "se": 0.09720141356834949
    },
    "seconds": 3154.161980122328
  },
  "1": {
    "n": 4,
    "win_percent": 47.67968369464292,
    "ci95": [
      45.646882303493875,
      49.712485085791954
    ],
    "se": 0.010371435669127764,
    "raw": {
      "n": 4,
      "win_percent": 42.73387579486575,
      "ci95": [
        26.089160932700484,
        59.378590657031026
      ],
      "se": 0.08492201460288405
    },
    "hybrid_control": {
      "n": 4,
      "win_percent": 49.57297022289631,
      "ci95": [
        48.20423119478581,
        50.94170925100679
      ],
      "se": 0.006983362388318842
    },
    "seconds": 0.0015346226282417774
  },
  "gap": {
    "percent": 2.761730831349837,
    "ci95": [
      -4.499254844004393,
      10.022716506704068
    ]
  }
}
```


### 19 November 11:56 UTC

HALF0 complete cohort, 8 trajectories per seat. Primary control: one-reply baseline, fixed coefficient 1.

| Policy | P1 wins [95% CI] | P2 wins [95% CI] |
|---|---|---|
| HALF0 | 22.036% [3.049, 41.023] | 47.814% [46.794, 48.834] |

Small cohorts are exploratory; sampling intervals exclude construction-particle approximation.

```json
{
  "0": {
    "n": 8,
    "win_percent": 22.03600057351122,
    "ci95": [
      3.0485630179620387,
      41.02343812906041
    ],
    "se": 0.09687468140586318,
    "raw": {
      "n": 8,
      "win_percent": 18.784571262559783,
      "ci95": [
        -0.4184406873022378,
        37.987583212421804
      ],
      "se": 0.09797455076460215
    },
    "hybrid_control": {
      "n": 8,
      "win_percent": 17.168541792261838,
      "ci95": [
        -12.457140947828215,
        46.79422453235189
      ],
      "se": 0.15115144255147986
    },
    "seconds": 3171.666152240243
  },
  "1": {
    "n": 8,
    "win_percent": 47.81432026751261,
    "ci95": [
      46.794372474921666,
      48.83426806010356
    ],
    "se": 0.005203815268321148,
    "raw": {
      "n": 8,
      "win_percent": 50.27658218280882,
      "ci95": [
        41.54186910497149,
        59.01129526064616
      ],
      "se": 0.04456486264202722
    },
    "hybrid_control": {
      "n": 8,
      "win_percent": 49.72713113950771,
      "ci95": [
        47.38726715003041,
        52.06699512898501
      ],
      "se": 0.011938081578965837
    },
    "seconds": 0.0031715217046439648
  },
  "gap": {
    "percent": 30.14967915897617,
    "ci95": [
      11.134867079297585,
      49.164491238654755
    ]
  }
}
```


### 19 November 13:06 UTC — interim interpretation and sample budget

Live check: 35 of the planned 384 scores have finished. Worker 82989 is
actively evaluating GSG (P1, trajectory index 5); GPU utilization was 99%,
with 47 GiB free disk. The process has been running for 8 hours 26 minutes,
including shared opening construction. The queue is not stalled.

Latest available estimates, **against each target's own approximate D1**:

| Target | P1 trajectories | P1 wins [nominal 95% CI] | P2 trajectories | P2 wins [nominal 95% CI] |
|---|---:|---|---:|---|
| HALF0 | 8 | 22.04% [3.05, 41.02] | 8 | 47.81% [46.79, 48.83] |
| GSG | 5 | 42.55% [23.24, 61.85] | 6 | 49.06% [48.23, 49.88] |
| A011 | 4 | 49.56% [42.59, 56.53] | 4 | 47.68% [45.65, 49.71] |

Interpretation:

- HALF0's P1 result is a substantial warning. Its raw score (18.78%) and
  independent hybrid-control score (17.17%) also point downwards, so this
  is not solely a negative correction from the primary control. They are
  estimates from the same trajectories, not independent confirmations.
- GSG may repair much of this weakness, but five P1 trajectories cannot
  establish the size of that gain or reliably rank it against A011.
- A011's P1 estimate is encouraging, not evidence of near-equilibrium play.
  Its interval is wide and the attacker is approximate.
- P2 estimates are much more stable under the preselected action control.
  That does not establish robustly low exploitability: sampling intervals
  exclude the finite hidden-history population used to construct D1.
- Normal intervals at n=4–8 can be misleadingly narrow before rare outcomes
  appear. Treat these as exploratory and finish the predeclared cohorts.

**Decision:** continue the already-running 64-per-seat queue for all three
targets, rotating through 8/16/32/64 per-seat cohorts. There were 349 further
scores pending at this check. No restart, duplicate evaluation, additional
training, or policy change is needed. The existing queue is ample for the
next assessment; do not extrapolate these first few trajectories into a
promise of 1 percentage point precision at 64. In particular, P1 remains the
precision bottleneck. Shared opening banks remain in memory and cached
attacker queries are reused as the sample count grows.

The per-record `seconds` field excludes shared opening/prefix construction;
very small P2 values there do not mean those evaluations were free.


### 19 November 14:32 UTC — why the campaign is slow

Read-only analysis of 66,000 timing events; no worker restart, solver change or
additional GPU pilot. Window: 04:40–14:32 UTC, approximately 9h52m.

| Component | Wall time so far |
|---|---:|
| Shared opening moments and scoring prefixes, all three targets | 165 min |
| HALF0 scoring after opening prefixes | 53 min |
| GSG scoring after opening prefixes, including current unfinished trajectory | 321 min |
| A011 scoring after opening prefixes | 53 min |

The opening work is shared over all 128 planned trajectories per target, not
repeated per game. Its split was HALF0 28+25 minutes, GSG 23+22 minutes,
A011 33+33 minutes (moments plus independent scoring prefixes). The first
pass supplies the full iterate mixture needed by D1; the second streams
independent scoring draws once that attacker has its opening moments.

**The continuing bottleneck is querying a search policy on hypothetical
raises.** One D1 decision may ask about dozens of raises, each inducing up to
eight different earlier hidden-state particles. Each new GSG PBS must build
its selective tree and integrate all 512 current-block iterates. D1 is shallow
in its own planning but invokes the defender's much deeper search repeatedly.

Examples: the three completed expensive GSG P1 trajectories took 85, 81 and
127 minutes. They invoked 320, 312 and 360 block-query solves respectively.
In the 127-minute trajectory, logged block queries accounted for 93 minutes,
with another 25 minutes in growth-stage setup, selection solves and selection;
remaining time includes final-tree construction outside those timers and
ordinary scoring overhead. This is not primarily terminal-payoff arithmetic.

Across the window GSG has completed 1,005 query solves, all at batch 1, and
2,745 growth stages. HALF0 has completed 444 batched queries (batches 4/8).
A011 has completed 1,522 queries, mostly batch 1: its faster batch8 path was
rejected because it changed the archived numerical policy appreciably.

Implementation headroom identified by code inspection, not yet timed:

- GSG's distinct particle trees/supports are processed serially. An efficient
  packed implementation would need to preserve each tree and hand support;
  naively taking their union changes the policy being evaluated.
- The GSG routing planner constructs a final tree/engine to identify block
  boundaries, then discards it. The value-query stage reconstructs the final
  tree with the saved extensions. Reusing prepared work within a bounded
  memory budget can remove this duplication; the three growth passes are
  not automatically rerun by that second construction.
- Only requested policy/moment rows are cached. A later request for previously
  unexported rows of the same block can trigger another full integration.
  Better row prefetching and selective retention are candidates; the present
  log lacks PBS identities needed to quantify this particular waste.

GPU utilization was 100%, but that only establishes ongoing kernel activity;
it does not prove efficient batching or saturation of useful arithmetic.
No evidence of a failed worker or disk guard was found.

The existing 64-per-seat target is therefore potentially a multi-day campaign,
not a quick precision top-up. Opening work is prepaid, but the GSG query cost
remains substantial. Improve query scheduling/reuse before increasing that
target further. No sample-budget or policy change was made during this review.


### 19 November 15:59 UTC

GSG complete cohort, 8 trajectories per seat. Primary control: one-reply baseline, fixed coefficient 1.

| Policy | P1 wins [95% CI] | P2 wins [95% CI] |
|---|---|---|
| GSG | 37.059% [22.201, 51.918] | 49.143% [48.526, 49.760] |

Small cohorts are exploratory; sampling intervals exclude construction-particle approximation.

```json
{
  "0": {
    "n": 8,
    "win_percent": 37.05945444133617,
    "ci95": [
      22.20112951622791,
      51.917779366444435
    ],
    "se": 0.0758077802301442,
    "raw": {
      "n": 8,
      "win_percent": 49.46889089271219,
      "ci95": [
        23.301160919853324,
        75.63662086557105
      ],
      "se": 0.13350882639213704
    },
    "hybrid_control": {
      "n": 8,
      "win_percent": 36.461725750039484,
      "ci95": [
        24.481705675742,
        48.44174582433696
      ],
      "se": 0.06112255139947695
    },
    "seconds": 24204.221136806533
  },
  "1": {
    "n": 8,
    "win_percent": 49.143149315677384,
    "ci95": [
      48.526499951037685,
      49.75979868031708
    ],
    "se": 0.003146170227753563,
    "raw": {
      "n": 8,
      "win_percent": 61.127476342246,
      "ci95": [
        55.163158047617834,
        67.09179463687417
      ],
      "se": 0.030430195380755934
    },
    "hybrid_control": {
      "n": 8,
      "win_percent": 48.1777767028423,
      "ci95": [
        45.48202479285261,
        50.87352861283199
      ],
      "se": 0.013753836275457605
    },
    "seconds": 0.02055349573493004
  },
  "gap": {
    "percent": 13.797396242986451,
    "ci95": [
      -1.0737192504459099,
      28.668511736418814
    ]
  }
}
```


### 19 November 16:31 UTC

A011 complete cohort, 8 trajectories per seat. Primary control: one-reply baseline, fixed coefficient 1.

| Policy | P1 wins [95% CI] | P2 wins [95% CI] |
|---|---|---|
| A011 | 54.461% [39.562, 69.360] | 48.085% [46.920, 49.249] |

Small cohorts are exploratory; sampling intervals exclude construction-particle approximation.

```json
{
  "0": {
    "n": 8,
    "win_percent": 54.461121873916255,
    "ci95": [
      39.56185448312689,
      69.36038926470562
    ],
    "se": 0.07601667036117021,
    "raw": {
      "n": 8,
      "win_percent": 51.88260676084424,
      "ci95": [
        27.032606218355937,
        76.73260730333254
      ],
      "se": 0.12678571705351177
    },
    "hybrid_control": {
      "n": 8,
      "win_percent": 53.74673194717426,
      "ci95": [
        40.216855649793985,
        67.27660824455455
      ],
      "se": 0.06902998110908305
    },
    "seconds": 5041.105171587784
  },
  "1": {
    "n": 8,
    "win_percent": 48.08462251318113,
    "ci95": [
      46.920325826807186,
      49.248919199555075
    ],
    "se": 0.005940289216193584,
    "raw": {
      "n": 8,
      "win_percent": 57.179923471963235,
      "ci95": [
        39.976159379233536,
        74.38368756469293
      ],
      "se": 0.0877743065955597
    },
    "hybrid_control": {
      "n": 8,
      "win_percent": 48.83935980013794,
      "ci95": [
        47.84483936782335,
        49.833880232452536
      ],
      "se": 0.005074083838339767
    },
    "seconds": 0.09036162588745356
  },
  "gap": {
    "percent": -2.545744387097386,
    "ci95": [
      -17.49043426531636,
      12.398945491121586
    ]
  }
}
```


### 19 November 17:31 UTC

HALF0 complete cohort, 16 trajectories per seat. Primary control: one-reply baseline, fixed coefficient 1.

| Policy | P1 wins [95% CI] | P2 wins [95% CI] |
|---|---|---|
| HALF0 | 22.614% [10.476, 34.752] | 47.570% [46.482, 48.657] |

Small cohorts are exploratory; sampling intervals exclude construction-particle approximation.

```json
{
  "0": {
    "n": 16,
    "win_percent": 22.614150776617855,
    "ci95": [
      10.476440905218606,
      34.75186064801711
    ],
    "se": 0.061927091180608414,
    "raw": {
      "n": 16,
      "win_percent": 16.562519641632047,
      "ci95": [
        5.221005849165297,
        27.904033434098796
      ],
      "se": 0.057864866288095666
    },
    "hybrid_control": {
      "n": 16,
      "win_percent": 22.40937001215173,
      "ci95": [
        5.267786402728894,
        39.55095362157457
      ],
      "se": 0.08745705923174917
    },
    "seconds": 6826.715585917234
  },
  "1": {
    "n": 16,
    "win_percent": 47.5695594219005,
    "ci95": [
      46.48167110545324,
      48.657447738347756
    ],
    "se": 0.005550450594118677,
    "raw": {
      "n": 16,
      "win_percent": 51.91378969326338,
      "ci95": [
        46.668106644368414,
        57.159472742158336
      ],
      "se": 0.026763689024974287
    },
    "hybrid_control": {
      "n": 16,
      "win_percent": 49.55292778413752,
      "ci95": [
        48.0010147124907,
        51.10484085578434
      ],
      "se": 0.007917923834932759
    },
    "seconds": 0.015996272675693035
  },
  "gap": {
    "percent": 29.816289801481645,
    "ci95": [
      17.62992439126498,
      42.00265521169831
    ]
  }
}
```
