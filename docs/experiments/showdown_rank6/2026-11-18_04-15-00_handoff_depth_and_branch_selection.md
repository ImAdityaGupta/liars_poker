# N006 handoff depth and expansion selection

## Question

Can we improve later decisions with deeper search and cheap HALF0 leaves,
while retaining the same N006 four-ply opening? Then, at PBSs actually reached
in play, can we identify which expansions deserve additional computation?

This is an autonomous research log. Small correctness and timing checks come
before larger comparisons. No new learner is launched merely to occupy the GPU.

## Preserved work

The N006 precision worker 11611 and its coordinator 11478 were suspended in RAM
on instance 61054688 at approximately 04:14 UTC, 18 November. This also prevents
the coordinator from automatically resuming learning. Its existing opening,
records, checkpoints and SQLite caches remain intact. The dense learner is
already checkpoint-paused. About 48 GiB of disk is free.

At the pause, completed independent confirmation: P2 1,024 trajectories,
47.8645% wins [47.6667, 48.0623]; P1 26 trajectories, 39.0242%
[32.1751, 45.8733]. P1's interval is an interim description, not a finished
precision result. These scores are against the existing approximate D1 attacker.

## Matched handoff study

All variants use the **identical saved N006 opening**, selected with its original
private linear iterate sampling. Changes begin only after the whole four-ply
block has finished.

| Variant | Middle-game continuation | Small tails |
|---|---|---|
| N006 | Frozen learned half-mixture correction; existing two/four-ply schedule | Terminal solve at at most 12 remaining raises |
| HALF2 | No learned correction; same two/four-ply schedule | Same |
| HALF4 | No learned correction; complete four-ply middle blocks | Same |

All use 512 CFR+ updates, exact CALL payoffs and matching average-policy belief
updates. HALF4 changes depth alone relative to HALF2: both use current-belief
backups, avoiding a comparison confounded with the older average-exact solver.
Four-ply blocks are played to completion; there is **no mid-block re-solve**.
Depth also changes the duration of commitment, so its effect includes both.

The opponent is frozen D1(N006), including its eight-particle approximation to
past private search states. New queries still model N006, never the candidate.
This tests a concrete weakness; it does **not** measure each candidate's own
exploitability. SQLite backups take consistent committed snapshots; research
queries write only to separate stores. No scoring cards, joint distribution or
private iterate are provided to attacker construction.

First screen: the first 16 already-generated confirmation streams in each seat,
selected in index order, with identical saved prefixes and RNG states across
variants. Existing N006 scores are reusable after replay validation. Paired
differences use a fixed unit reply control; individual scores and intervals are
also reported. This is exploratory, not a new independent confirmation test.
Any selected policy needs a fresh test and ultimately its own attacker.

## Actual-PBS investigation

Record the exact public history and both deployment reach vectors at every
boundary encountered in the study. Do not substitute random or uniform ranges.
Compare shallow and deeper solutions on the same positions. Separate search
convergence, depth sensitivity, cost and out-of-search scoring; a deeper model's
own value is not proof of better full-game play.

Candidate selectors will be tested against measured changes rather than assumed
to work: probability of reaching a branch, hand-weighted action uncertainty,
shallow/deep disagreement, and cost-aware combinations. Keep a random expansion
allocation to expose mistakes made by the selector. Numerical proximity between
claims is not an importance measure. Full action legality and information-set
consistency must survive any selective expansion.

## Log

### 04:15 UTC — implementation started

The live precision processes are safely suspended. Reusing saved opening
prefixes avoids rebuilding the large opening or storing all CFR iterates.
The first implementation separates the defender's suffix from the frozen
attacker's N006 model and records compact PBSs for subsequent depth experiments.

### 04:24 UTC

Matched handoff screen completed for 4 streams per requested seat. Descriptive results:

```json
{
  "p1": {
    "individual": {
      "N006": {
        "n": 4,
        "win_percent": 51.3418670330526,
        "ci95": [
          39.128477511681695,
          63.55525655442351
        ],
        "seconds": 12.394112043548375
      },
      "HALF2": {
        "n": 4,
        "win_percent": 51.04686070269988,
        "ci95": [
          38.590734738931474,
          63.50298666646829
        ],
        "seconds": 3.000537556130439
      },
      "HALF4": {
        "n": 4,
        "win_percent": 51.02726691796951,
        "ci95": [
          38.54924333302549,
          63.505290502913546
        ],
        "seconds": 113.51825344422832
      }
    },
    "paired": {
      "HALF2": {
        "n": 4,
        "gain_pp": -0.2950063303527248,
        "ci95": [
          -0.8776721475175222,
          0.2876594868120726
        ]
      },
      "HALF4": {
        "n": 4,
        "gain_pp": -0.31460011508309543,
        "ci95": [
          -0.8132742247132193,
          0.18407399454702847
        ]
      }
    }
  },
  "p2": {
    "individual": {
      "N006": {
        "n": 4,
        "win_percent": 48.918966627999254,
        "ci95": [
          48.52531147050834,
          49.312621785490165
        ],
        "seconds": 2.221854959614575
      },
      "HALF2": {
        "n": 4,
        "win_percent": 48.918966627999254,
        "ci95": [
          48.52531147050834,
          49.312621785490165
        ],
        "seconds": 2.2062736372463405
      },
      "HALF4": {
        "n": 4,
        "win_percent": 48.918966627999254,
        "ci95": [
          48.52531147050834,
          49.312621785490165
        ],
        "seconds": 2.115907012950629
      }
    },
    "paired": {
      "HALF2": {
        "n": 4,
        "gain_pp": -1.3877787807814457e-15,
        "ci95": [
          -4.107825191113079e-15,
          1.3322676295501878e-15
        ]
      },
      "HALF4": {
        "n": 4,
        "gain_pp": -1.3877787807814457e-15,
        "ci95": [
          -4.107825191113079e-15,
          1.3322676295501878e-15
        ]
      }
    }
  }
}
```

### 04:34 UTC

Matched handoff screen completed for 16 streams per requested seat. Descriptive results:

```json
{
  "p1": {
    "individual": {
      "N006": {
        "n": 16,
        "win_percent": 38.04739485276356,
        "ci95": [
          27.171860276313296,
          48.92292942921382
        ],
        "seconds": 33.04348869342357
      },
      "HALF2": {
        "n": 16,
        "win_percent": 39.20978085699197,
        "ci95": [
          29.3894204208755,
          49.03014129310843
        ],
        "seconds": 15.136415846645832
      },
      "HALF4": {
        "n": 16,
        "win_percent": 38.30309368790085,
        "ci95": [
          27.939975847499714,
          48.66621152830198
        ],
        "seconds": 389.35436282819137
      }
    },
    "paired": {
      "HALF2": {
        "n": 16,
        "gain_pp": 1.1623860042284062,
        "ci95": [
          -1.2885428116831905,
          3.6133148201400025
        ]
      },
      "HALF4": {
        "n": 16,
        "gain_pp": 0.25569883513728625,
        "ci95": [
          -0.694392286453611,
          1.2057899567281836
        ]
      }
    }
  },
  "p2": {
    "individual": {
      "N006": {
        "n": 16,
        "win_percent": 47.2711824780458,
        "ci95": [
          45.93197487268408,
          48.61039008340753
        ],
        "seconds": 8.833390639163554
      },
      "HALF2": {
        "n": 16,
        "win_percent": 47.61102590993465,
        "ci95": [
          46.44367862781974,
          48.77837319204955
        ],
        "seconds": 23.53732264554128
      },
      "HALF4": {
        "n": 16,
        "win_percent": 47.559493220554984,
        "ci95": [
          46.38861962559746,
          48.730366815512504
        ],
        "seconds": 75.48070851899683
      }
    },
    "paired": {
      "HALF2": {
        "n": 16,
        "gain_pp": 0.3398434318888383,
        "ci95": [
          -0.3262496946132855,
          1.0059365583909623
        ]
      },
      "HALF4": {
        "n": 16,
        "gain_pp": 0.288310742509176,
        "ci95": [
          -0.2767783128088096,
          0.8533997978271615
        ]
      }
    }
  }
}
```

## First 16-stream handoff result

![Individual handoff scores and paired changes](../../figures/pbs_handoff_20261118.png)

| Suffix | P1 win % [95% CI] | P2 win % [95% CI] |
|---|---|---|
| N006 | 38.047 [27.172, 48.923] | 47.271 [45.932, 48.610] |
| HALF2 | 39.210 [29.389, 49.030] | 47.611 [46.444, 48.778] |
| HALF4 | 38.303 [27.940, 48.666] | 47.559 [46.389, 48.730] |

No established benefit from either suffix replacement. The individual P1 scores remain imprecise; paired changes are more informative for this small study. HALF4 costs much more than HALF2 and did not produce a larger measured gain here. This does not show that deeper solving is generally ineffective.

- P1: 12/16 sampled streams reached the suffix; 13 boundary solves. Maximum original replay score/reply-control error: 0/0.
- P2: 4/16 sampled streams reached the suffix; 6 boundary solves. Maximum original replay score/reply-control error: 0/0.

The pilot used committed snapshots of the original attacker caches (about 0.5 GiB); it did not rebuild a fresh attacker for each candidate. All original evaluation artifacts remain untouched.

Validation: five handoff tests and eight existing scoring tests passed on the VM, including CUDA paths. The first smoke exposed an overly strict comparison of an unused stochastic control and a duplicate logging field. Both were fixed before the screen; raw outcomes and the used deterministic reply control reproduce the original results.

### Next diagnostic: selection must earn its cost

The first selection screen expands 10% of frontier **count**. That gives different computational costs because lower-claim frontiers have larger subtrees. The follow-up uses an exact extra-edge budget. Reach/entropy scores are hypotheses; a new analytic probe measures how much an opponent can refute HALF0’s assumed CALL after observing the proposed raise. This preserves opponent information sets and may identify bad leaf assumptions more directly. Explicit small-game enumeration tests cover that calculation.

### 04:46 UTC — actual-PBS expansion screen

4 real boundary PBSs; 512 updates per solve; 10% of depth-two frontiers expanded by each selector. Full legal action sets retained. Local agreement with the full four-ply solve is a diagnostic, not a strength certificate.

| Latest claim | Public ply | Method | Seconds | Edges | Root TV to full |
|---|---|---|---|---|---|
| 26 | 4 | shallow | 21.05 | 1,032 | 15.01% |
| 26 | 4 | full | 91.78 | 161,465 | 0.00% |
| 26 | 4 | reach | 33.88 | 30,627 | 4.22% |
| 26 | 4 | cf | 33.04 | 27,229 | 6.40% |
| 26 | 4 | cost | 29.46 | 14,893 | 9.04% |
| 26 | 4 | entropy | 34.10 | 31,237 | 4.30% |
| 26 | 4 | random | 29.26 | 15,467 | 14.78% |
| 32 | 4 | shallow | 17.16 | 777 | 3.82% |
| 32 | 4 | full | 53.18 | 90,132 | 0.00% |
| 32 | 4 | reach | 21.62 | 5,499 | 0.25% |
| 32 | 4 | cf | 22.86 | 7,813 | 0.69% |
| 32 | 4 | cost | 20.89 | 4,159 | 0.59% |
| 32 | 4 | entropy | 21.51 | 5,499 | 0.25% |
| 32 | 4 | random | 24.06 | 10,712 | 3.88% |
| 33 | 4 | shallow | 16.20 | 738 | 1.42% |
| 33 | 4 | full | 48.03 | 81,063 | 0.00% |
| 33 | 4 | reach | 22.85 | 9,127 | 0.18% |
| 33 | 4 | cf | 20.73 | 5,399 | 0.84% |
| 33 | 4 | cost | 19.06 | 3,343 | 0.89% |
| 33 | 4 | entropy | 22.90 | 9,127 | 0.18% |
| 33 | 4 | random | 23.17 | 9,160 | 1.42% |
| 56 | 4 | shallow | 4.82 | 117 | 0.12% |
| 56 | 4 | full | 5.67 | 1,690 | 0.00% |
| 56 | 4 | reach | 5.51 | 377 | 0.08% |
| 56 | 4 | cf | 5.57 | 401 | 0.08% |
| 56 | 4 | cost | 5.37 | 185 | 0.10% |
| 56 | 4 | entropy | 5.44 | 358 | 0.08% |
| 56 | 4 | random | 5.67 | 328 | 0.10% |

## Numerical audit and useful speed improvement

The finite performance sweep compared 28 production-shaped solves. Skipping the unused seat's leaf-value contractions reproduced the reference policy exactly in all four tested solve configurations. Representative 128-update times:

| Latest claim | Depth | Original (s) | Seat-only (s) | Speedup |
|---|---|---|---|---|
| 26 | 2 | 4.969 | 3.332 | 1.49x |
| 26 | 4 | 22.449 | 16.848 | 1.33x |
| 56 | 2 | 1.173 | 0.895 | 1.31x |
| 56 | 4 | 1.376 | 1.109 | 1.24x |

Packing heterogeneous last claims into larger GEMMs was up to about six times faster on a small two-ply tree, but only modestly faster at four plies. This is not a sixfold whole-policy speedup. Very small packed chunks made four-ply solving slower.

The packed and grouped formulas agree in float64 at the three examined actual PBSs. Float32 changes a few almost-tied best-action choices (selected-action loss below 0.000001 utility in the single-leaf audit). Weighted leaf-value differences were around 1e-7; repeated CFR can amplify these into policy differences. No payoff/sign bug was found in this audit. Packed arithmetic is not silently substituted into the matched handoff experiment.

The 20-remaining-claim terminal diagnostic exhausted memory only during final average-policy materialization after 2,048 updates. The three smaller completed cases were retained. The diagnostic now releases solver graphs before normalization, normalizes one layer at a time, and evaluates each best response separately; small-game results match the original path exactly. A retry is queued. Production evaluator files remain unchanged.

### 05:21 UTC — actual-PBS expansion screen

6 real boundary PBSs; 512 updates per solve; 10% of extra edges of the full four-ply expansion per selector. Full legal action sets retained. Local agreement with the full four-ply solve is a diagnostic, not a strength certificate.

| Latest claim | Public ply | Method | Seconds | Edges | Root TV to full |
|---|---|---|---|---|---|
| 26 | 4 | shallow | 13.95 | 1,032 | 15.01% |
| 26 | 4 | full | 68.24 | 161,465 | 0.00% |
| 26 | 4 | reach | 22.28 | 17,073 | 8.58% |
| 26 | 4 | cf | 22.69 | 17,074 | 9.36% |
| 26 | 4 | random | 22.03 | 17,073 | 14.68% |
| 26 | 4 | refute | 22.50 | 17,074 | 9.80% |
| 26 | 4 | refute_cf | 21.34 | 17,075 | 11.52% |
| 29 | 4 | shallow | 12.21 | 900 | 1.89% |
| 29 | 4 | full | 52.54 | 121,930 | 0.00% |
| 29 | 4 | reach | 19.27 | 13,003 | 0.25% |
| 29 | 4 | cf | 19.29 | 13,001 | 0.71% |
| 29 | 4 | random | 19.83 | 13,002 | 1.90% |
| 29 | 4 | refute | 19.37 | 13,002 | 0.38% |
| 29 | 4 | refute_cf | 19.54 | 13,002 | 1.24% |
| 32 | 4 | shallow | 11.20 | 777 | 16.74% |
| 32 | 4 | full | 39.67 | 90,132 | 0.00% |
| 32 | 4 | reach | 17.37 | 9,711 | 1.02% |
| 32 | 4 | cf | 16.99 | 9,711 | 1.27% |
| 32 | 4 | random | 17.89 | 9,710 | 16.77% |
| 32 | 4 | refute | 17.57 | 9,710 | 9.28% |
| 32 | 4 | refute_cf | 16.75 | 9,711 | 4.82% |
| 32 | 4 | shallow | 11.24 | 777 | 2.28% |
| 32 | 4 | full | 39.69 | 90,132 | 0.00% |
| 32 | 4 | reach | 17.52 | 9,712 | 1.17% |
| 32 | 4 | cf | 17.30 | 9,711 | 1.21% |
| 32 | 4 | random | 17.71 | 9,712 | 2.26% |
| 32 | 4 | refute | 17.47 | 9,711 | 0.70% |
| 32 | 4 | refute_cf | 16.90 | 9,710 | 1.52% |
| 44 | 6 | shallow | 7.24 | 375 | 0.78% |
| 44 | 6 | full | 13.28 | 19,925 | 0.00% |
| 44 | 6 | reach | 9.58 | 2,329 | 0.01% |
| 44 | 6 | cf | 9.32 | 2,328 | 0.33% |
| 44 | 6 | random | 9.53 | 2,330 | 0.97% |
| 44 | 6 | refute | 9.38 | 2,329 | 0.91% |
| 44 | 6 | refute_cf | 9.14 | 2,328 | 0.72% |
| 56 | 4 | shallow | 3.61 | 117 | 0.12% |
| 56 | 4 | full | 4.44 | 1,690 | 0.00% |
| 56 | 4 | reach | 4.18 | 274 | 0.08% |
| 56 | 4 | cf | 4.22 | 274 | 0.11% |
| 56 | 4 | random | 4.37 | 274 | 0.09% |
| 56 | 4 | refute | 4.23 | 272 | 0.10% |
| 56 | 4 | refute_cf | 4.38 | 274 | 0.10% |

## Equal-cost branch-selection follow-up

This screen holds **extra public edges** approximately equal across selectors. Every legal action remains represented, and expansion adds two plies to a public frontier for all hands. Selection is based only on the local PBS. It does not know the scoring deal or the deeper answer.

Reach prioritizes jointly likely branches; CF includes unilateral deviations; refutation measures the gain from replacing HALF0's assumed CALL with a better response; refute-CF removes the acting player's earlier action probabilities from that probe. Random selection is a compute-matched reference.

| Claim | Method | Seconds | Edges | Root TV from full4 |
|---|---|---|---|---|
| 26 | shallow | 13.95 | 1,032 | 15.013% |
| 26 | full | 68.24 | 161,465 | 0.000% |
| 26 | reach | 22.28 | 17,073 | 8.584% |
| 26 | cf | 22.69 | 17,074 | 9.357% |
| 26 | random | 22.03 | 17,073 | 14.679% |
| 26 | refute | 22.50 | 17,074 | 9.799% |
| 26 | refute_cf | 21.34 | 17,075 | 11.518% |
| 29 | shallow | 12.21 | 900 | 1.895% |
| 29 | full | 52.54 | 121,930 | 0.000% |
| 29 | reach | 19.27 | 13,003 | 0.246% |
| 29 | cf | 19.29 | 13,001 | 0.705% |
| 29 | random | 19.83 | 13,002 | 1.899% |
| 29 | refute | 19.37 | 13,002 | 0.377% |
| 29 | refute_cf | 19.54 | 13,002 | 1.236% |
| 32 | shallow | 11.20 | 777 | 16.745% |
| 32 | full | 39.67 | 90,132 | 0.000% |
| 32 | reach | 17.37 | 9,711 | 1.019% |
| 32 | cf | 16.99 | 9,711 | 1.270% |
| 32 | random | 17.89 | 9,710 | 16.766% |
| 32 | refute | 17.57 | 9,710 | 9.281% |
| 32 | refute_cf | 16.75 | 9,711 | 4.816% |
| 32 | shallow | 11.24 | 777 | 2.282% |
| 32 | full | 39.69 | 90,132 | 0.000% |
| 32 | reach | 17.52 | 9,712 | 1.171% |
| 32 | cf | 17.30 | 9,711 | 1.207% |
| 32 | random | 17.71 | 9,712 | 2.262% |
| 32 | refute | 17.47 | 9,711 | 0.698% |
| 32 | refute_cf | 16.90 | 9,710 | 1.521% |
| 44 | shallow | 7.24 | 375 | 0.784% |
| 44 | full | 13.28 | 19,925 | 0.000% |
| 44 | reach | 9.58 | 2,329 | 0.006% |
| 44 | cf | 9.32 | 2,328 | 0.328% |
| 44 | random | 9.53 | 2,330 | 0.974% |
| 44 | refute | 9.38 | 2,329 | 0.909% |
| 44 | refute_cf | 9.14 | 2,328 | 0.723% |
| 56 | shallow | 3.61 | 117 | 0.116% |
| 56 | full | 4.44 | 1,690 | 0.000% |
| 56 | reach | 4.18 | 274 | 0.078% |
| 56 | cf | 4.22 | 274 | 0.111% |
| 56 | random | 4.37 | 274 | 0.093% |
| 56 | refute | 4.23 | 272 | 0.105% |
| 56 | refute_cf | 4.38 | 274 | 0.104% |

![Equal-budget selection results](../../figures/pbs_frontier_cost_20261118.png)

The shallow solve and selection probe are additional setup work. Per-method times above measure the resulting solve, so policy-level timing must add this overhead. A good match to full4 can still match a wrong leaf approximation; terminal certificates and whole-game checks are needed as separate evidence.

## Complete-tail checks on four encountered PBSs

At each actual PBS, solve the complete remaining game with terminal payoffs and 2,048 CFR+ updates. The reported reference gap is computed by exact best responses. Then replace **only the first two plies** with the candidate search policy, retaining the same complete-tail continuation for all candidates. This isolates planning quality; it is neither a whole-game exploitability estimate nor an evaluation of deploying repeated candidate resolves.

| Latest claim | Remaining raises | Reference gap (pp) | HALF2 extra gap | HALF4 extra gap | HALF6 extra gap | Reach 10% | Refutation 10% |
|---|---|---|---|---|---|---|---|
| 59 | 10 | 0.00063 | 0.03479 | 0.00503 | 0.00419 | 0.03289 | 0.02956 |
| 57 | 12 | 0.00035 | 0.12773 | 0.00152 | 0.00102 | 0.00457 | 0.00484 |
| 56 | 13 | 0.00021 | 0.08363 | 0.00439 | 0.00262 | 0.07513 | 0.07614 |
| 49 | 20 | 0.00215 | 0.36752 | 0.03624 | 0.01554 | 0.20641 | 0.37624 |

![Complete-tail checks](../../figures/pbs_terminal_depth_20261118.png)

Candidates use 512 updates. “10%” here means added-edge budget, not number of frontier nodes. A reference solve is approximate equilibrium with a measured residual gap; exact refers to the subsequent best-response calculation. The positions are deliberately selected diagnostic examples, not a reach-weighted estimate of overall benefit.

## Belief mismatch can dominate local search error

A separate saved-data audit reconstructs the fourth public action from the original prefix RNG and the cached frozen attacker. The reconstructed public history and internal PBS match the recorded handoff (CPU/GPU normalization checked within 2e-8). The scoring joint distribution is used **only offline**, never passed to branch selection, the playable resolver, or attacker construction.

On the 12 P1 and 4 P2 streams that reached a non-forced first handoff, the mean conditional opponent-hand TV between internal model beliefs and the actual scored distribution was about 90.6% and 88.5%, respectively. These are distributions conditioned on the sampled stream; a mixture over hidden draws is a different object. This is not automatically a programming error: opponent actions follow D1, while the internal beliefs follow the modeled average policy.

For three complete tails, compare the same model-PBS equilibrium policy under (a) its original beliefs and (b) the scoring distribution. The latter factors into valid compatible-deal likelihoods to L1 error below 3e-16. Also solve a hindsight game with those scoring likelihoods. That hindsight policy is **not deployable without knowing the opponent/hidden-state information used by this diagnostic**.

| Latest claim | Target seat | Model-PBS gap (pp) | Same policy, scoring-distribution gap (pp) | Target guarantee, same policy | Target guarantee, hindsight oracle |
|---|---|---|---|---|---|
| 56 | P1 | 0.000207 | 47.78065 | 52.219% | 100.000% |
| 59 | P1 | 0.000628 | 55.49081 | 29.898% | 75.559% |
| 57 | P2 | 0.000351 | 0.00003 | 0.952% | 0.952% |

Interpretation: deeper search can solve the assumed conditional game much better without repairing upstream strategy/belief inconsistency. Two examples have a large mismatch; one does not. These conditional examples do not estimate whole-game exploitability, do not prove the belief update code is wrong, and do not establish a profitable deployable range adjustment. They motivate retaining a full-game attacker check and eventually examining safety/reference values, rather than equating local convergence with global strength.

## A bounded hand-support compression opportunity

Another structural opportunity is private-hand concentration. Restrict each player to a set of hands whose omitted marginal mass is at most half a chosen budget; measure the joint compatible-deal mass discarded exactly. This removes private hands, not public actions.

If discarded joint mass is delta, then any legal extension of the kept-game policies satisfies this conditional-game bound:

`full gap <= delta + (1 - delta) * kept-game gap`

Here gaps are fractions; multiply by 100 for percentage points. Each seat's worst-case win rate is at least `(1-delta)` times its kept-game guarantee. This follows by splitting any fixed-policy/deviation payoff over kept and discarded chance deals. A small-game test explicitly lifts the policy and checks exact best responses. It is not a whole-game safety bound when the root beliefs are wrong.

| Public ply | Latest claim | Kept P1/P2 hands | Joint mass discarded | Padded matrix-work fraction |
|---|---|---|---|---|
| 6 | 63 | 86 / 111 | 0.00975% | 20.36% |
| 4 | 56 | 77 / 82 | 0.00942% | 11.11% |
| 4 | 49 | 179 / 79 | 0.00975% | 52.95% |
| 6 | 44 | 73 / 84 | 0.00982% | 11.66% |
| 8 | 48 | 33 / 16 | 0.00774% | 1.80% |

The ply-eight example retains 33/16 hands instead of 246/246 while discarding less than 0.01% of its modeled chance mass. That could make complete solving materially cheaper. Timings/certificates are queued; this envelope is not yet a measured speedup or a deployed pruning rule.

## Growing the tree versus only increasing iterations

The reference is now full four-ply search with **2,048 updates**, rather than treating the original 512-update policy as converged. Selected trees still contain every legal action, with a 10% added-edge budget. Each growth pass solves the current tree, recomputes frontier reach, and adds another share of the budget; the final policy is then solved from scratch on the selected tree.

| PBS / claim | Growth schedule + final updates | Total seconds | Root TV from full4/2048 |
|---|---|---|---|
| A / 26 | full2048 | 262.84 | 0.000% |
| A / 26 | one128 | 26.69 | 8.388% |
| A / 26 | two128 | 33.19 | 7.433% |
| A / 26 | four64 | 37.31 | 5.756% |
| A / 26 | two128_2048 | 95.15 | 6.048% |
| B / 29 | full2048 | 202.19 | 0.000% |
| B / 29 | one128 | 23.12 | 0.437% |
| B / 29 | two128 | 28.80 | 0.390% |
| B / 29 | four64 | 33.26 | 0.483% |
| B / 29 | two128_2048 | 81.71 | 0.098% |
| C / 32 | full2048 | 152.00 | 0.000% |
| C / 32 | one128 | 20.86 | 1.382% |
| C / 32 | two128 | 26.53 | 1.129% |
| C / 32 | four64 | 29.89 | 1.094% |
| C / 32 | two128_2048 | 74.63 | 0.214% |

On PBS A, four 64-update growth passes plus 512 final updates took 37.3 seconds and reduced TV to 5.76%, compared with 8.39% for one 128-update selection pass. Increasing the final solve to 2,048 updates after two growth passes took 95.1 seconds and reached 6.05%. On PBS C, extra final updates were much more effective. This supports adaptive allocation, but does not identify a universally best schedule.

All times include selection. Root-policy agreement is a diagnostic, not a win-rate or exploitability result. These three positions were chosen from the initial handoff pilot; a subsequent whole-game comparison needs fresh streams.

## Concrete changes at an encountered decision

The hardest early example has public actions: RankHigh 1 of rank 6 -> Pair 2 of rank 3 -> Pair 2 of rank 5 -> TwoPair 2 of rank 4, 2 of rank 6. The changes are concentrated in particular hands, rather than being a uniform shift toward raising.

| Own ranks | Action | HALF2 | HALF4 |
|---|---|---|---|
| 1, 2, 4, 5, 5 | CALL | 95.50% | 43.54% |
| 1, 2, 4, 5, 5 | TwoPair 2 of rank 5, 2 of rank 6 | 0.81% | 30.75% |
| 1, 2, 4, 5, 5 | Trips 3 of rank 2 | 0.70% | 7.69% |
| 1, 2, 4, 5, 5 | Trips 3 of rank 5 | 2.90% | 9.65% |
| 1, 3, 4, 5, 5 | TwoPair 2 of rank 5, 2 of rank 6 | 43.50% | 84.96% |
| 1, 3, 4, 5, 5 | Trips 3 of rank 5 | 53.65% | 14.38% |
| 1, 3, 4, 5, 5 | Trips 3 of rank 3 | 2.79% | 0.22% |
| 1, 3, 4, 5, 5 | CALL | 0.00% | 0.21% |

These are reach-weighted average CFR policies from the local diagnostic. Actual play still samples a private linear-weighted iterate and follows its whole block. The differences show what deeper planning changes; they do not by themselves prove that the changed actions are better.

## Why ordinary reach is useful but insufficient

![Selected public branches](../../figures/pbs_expansion_coverage_20261118.png)

A 10% added-edge budget covers **93.46%, 99.64%, and 99.99%** of the shallow policy's depth-two frontier reach at PBSs A, B, and C. These percentages are conditional on reaching that frontier; the frontier itself receives 30.86%, 3.68%, and 33.96% of root probability, respectively.

That is encouraging for selective work, but it is not enough to justify a probability cutoff. On PBS A, the same selection covers only 31.46% of the unilateral-deviation importance score. A currently unlikely action can become attractive after its continuation is improved. The CF selector covers more of that score but performed less well in the initial solve comparison. This is why staged re-solving is more promising than a permanently fixed list of "important" histories.

The heatmaps use public two-action sequences, not private hands. Category boundaries are shown; numerical closeness of raises is not used as a selection feature. No actions are removed.

## Measured compressed complete-tail solves

Measured complete-game solves after private-hand compression, with 2,048 CFR+ updates and exact conditional best-response certificates. No public action is removed. The final bound adds the exact omitted compatible-deal mass to the kept-game residual gap.

| Claim | Raises left | Kept P1/P2 | Removed chance mass | Seconds | Peak GPU GiB | Full conditional gap bound (pp) |
|---|---|---|---|---|---|---|
| 56 | 13 | 150 / 142 | 0.000098% | 14.28 | 0.16 | 0.000304 |
| 56 | 13 | 77 / 82 | 0.009417% | 13.04 | 0.18 | 0.009559 |
| 49 | 20 | 237 / 136 | 0.000098% | 427.89 | 13.41 | 0.002235 |
| 49 | 20 | 179 / 79 | 0.009746% | 329.62 | 10.25 | 0.011644 |
| 48 | 21 | 65 / 32 | 0.000097% | 246.29 | 7.82 | 0.000199 |
| 48 | 21 | 33 / 16 | 0.007743% | 139.54 | 4.35 | 0.007843 |

Peak memory is this process's PyTorch allocation; the paused precision worker separately occupies about 4.2 GiB. The claim-49 uncompressed complete-tail solve took 441.7 seconds in the earlier diagnostic. Bounds apply to the stated model PBS and any legal extension on discarded hands; they do not fix the belief mismatch described above or establish whole-game safety.

### 06:15 UTC

Matched handoff screen completed for 1 streams per requested seat. Descriptive results:

```json
{
  "p1": {
    "individual": {
      "N006": {
        "n": 16,
        "win_percent": 38.04739485276356,
        "ci95": [
          27.171860276313296,
          48.92292942921382
        ],
        "seconds": 33.04348869342357
      },
      "HALF2": {
        "n": 16,
        "win_percent": 39.20978085699197,
        "ci95": [
          29.3894204208755,
          49.03014129310843
        ],
        "seconds": 15.136415846645832
      },
      "HALF4": {
        "n": 16,
        "win_percent": 38.30309368790085,
        "ci95": [
          27.939975847499714,
          48.66621152830198
        ],
        "seconds": 389.35436282819137
      },
      "GROW": {
        "n": 1,
        "win_percent": 42.72630142039559,
        "ci95": null,
        "seconds": 25.684463161043823
      }
    },
    "paired": {
      "HALF2": {
        "n": 16,
        "gain_pp": 1.1623860042284062,
        "ci95": [
          -1.2885428116831905,
          3.6133148201400025
        ]
      },
      "HALF4": {
        "n": 16,
        "gain_pp": 0.25569883513728625,
        "ci95": [
          -0.694392286453611,
          1.2057899567281836
        ]
      },
      "GROW": {
        "n": 1,
        "gain_pp": -1.127335404000318,
        "ci95": null
      }
    }
  },
  "p2": {
    "individual": {
      "N006": {
        "n": 16,
        "win_percent": 47.2711824780458,
        "ci95": [
          45.93197487268408,
          48.61039008340753
        ],
        "seconds": 8.833390639163554
      },
      "HALF2": {
        "n": 16,
        "win_percent": 47.61102590993465,
        "ci95": [
          46.44367862781974,
          48.77837319204955
        ],
        "seconds": 23.53732264554128
      },
      "HALF4": {
        "n": 16,
        "win_percent": 47.559493220554984,
        "ci95": [
          46.38861962559746,
          48.730366815512504
        ],
        "seconds": 75.48070851899683
      }
    },
    "paired": {
      "HALF2": {
        "n": 16,
        "gain_pp": 0.3398434318888383,
        "ci95": [
          -0.3262496946132855,
          1.0059365583909623
        ]
      },
      "HALF4": {
        "n": 16,
        "gain_pp": 0.288310742509176,
        "ci95": [
          -0.2767783128088096,
          0.8533997978271615
        ]
      }
    }
  },
  "splits": {
    "pilot": {
      "p1": {
        "individual": {
          "N006": {
            "n": 16,
            "win_percent": 38.04739485276356,
            "ci95": [
              27.171860276313296,
              48.92292942921382
            ],
            "seconds": 33.04348869342357
          },
          "HALF2": {
            "n": 16,
            "win_percent": 39.20978085699197,
            "ci95": [
              29.3894204208755,
              49.03014129310843
            ],
            "seconds": 15.136415846645832
          },
          "HALF4": {
            "n": 16,
            "win_percent": 38.30309368790085,
            "ci95": [
              27.939975847499714,
              48.66621152830198
            ],
            "seconds": 389.35436282819137
          },
          "GROW": {
            "n": 1,
            "win_percent": 42.72630142039559,
            "ci95": null,
            "seconds": 25.684463161043823
          }
        },
        "paired": {
          "HALF2": {
            "n": 16,
            "gain_pp": 1.1623860042284062,
            "ci95": [
              -1.2885428116831905,
              3.6133148201400025
            ]
          },
          "HALF4": {
            "n": 16,
            "gain_pp": 0.25569883513728625,
            "ci95": [
              -0.694392286453611,
              1.2057899567281836
            ]
          },
          "GROW": {
            "n": 1,
            "gain_pp": -1.127335404000318,
            "ci95": null
          }
        }
      },
      "p2": {
        "individual": {
          "N006": {
            "n": 16,
            "win_percent": 47.2711824780458,
            "ci95": [
              45.93197487268408,
              48.61039008340753
            ],
            "seconds": 8.833390639163554
          },
          "HALF2": {
            "n": 16,
            "win_percent": 47.61102590993465,
            "ci95": [
              46.44367862781974,
              48.77837319204955
            ],
            "seconds": 23.53732264554128
          },
          "HALF4": {
            "n": 16,
            "win_percent": 47.559493220554984,
            "ci95": [
              46.38861962559746,
              48.730366815512504
            ],
            "seconds": 75.48070851899683
          }
        },
        "paired": {
          "HALF2": {
            "n": 16,
            "gain_pp": 0.3398434318888383,
            "ci95": [
              -0.3262496946132855,
              1.0059365583909623
            ]
          },
          "HALF4": {
            "n": 16,
            "gain_pp": 0.288310742509176,
            "ci95": [
              -0.2767783128088096,
              0.8533997978271615
            ]
          }
        }
      }
    },
    "confirmation": {
      "p1": {
        "individual": {},
        "paired": {}
      },
      "p2": {
        "individual": {},
        "paired": {}
      }
    }
  }
}
```

### 06:15 UTC - confirmation queue

Launch fixed 64-stream-per-seat handoff comparison. The initial 16 streams are the exploratory pilot; streams 16 onward are reported separately as confirmation. GROW uses four 64-update selection passes, a 10% added-edge budget, and a fresh 512-update final solve. All candidates retain the N006 opening, private linear iterate sampling, whole-block commitment, and the same frozen D1(N006) opponent. This is not own-D1 exploitability. No learned weights change. Results and query caches commit after each trajectory. After completion, resume the original suspended N006 precision campaign.

## Value-error probes and complete-action bundles

Two additional allocation ideas were tested. The value-error probe runs 32-update two-ply solves at the shallow frontier in batches, then prioritizes discrepancies from HALF0. The bundle selector expands all opponent replies after selected root actions, which avoids allocating depth to only some replies of an action. Both retain all actions in the final game.

| PBS / claim | Selector | Probe seconds | Final solve seconds | Root TV from full4/512 |
|---|---|---|---|---|
| A / 26 | probe | 43.47 | 22.39 | 8.537% |
| A / 26 | probe_cf | 43.47 | 22.25 | 9.818% |
| B / 29 | probe | 33.35 | 19.64 | 0.445% |
| B / 29 | probe_cf | 33.35 | 19.71 | 0.448% |
| C / 32 | probe | 26.58 | 17.22 | 0.847% |
| C / 32 | probe_cf | 26.58 | 16.05 | 1.334% |
| A / 26 | bundle | 0.00 | 23.01 | 9.632% |
| B / 29 | bundle | 0.00 | 18.95 | 0.162% |
| C / 32 | bundle | 0.00 | 16.44 | 0.810% |

Probe time is paid once per PBS and shared across its probe-based selectors in this experiment. It must be added to solve time when judging a playable policy. The bundle selector uses an initial shallow solve, whose cost is also additional. Reference here is full4/512, distinct from the stronger reference in the growth study.

### 06:20 UTC

Progress: 16 matched streams scheduled per seat. Fixed D1(N006); no own-attacker claim.

| Suffix | Seat | N | Win % [descriptive 95% CI] |
|---|---|---|---|
| N006 | P1 | 16 | 38.047 [27.172, 48.923] |
| HALF2 | P1 | 16 | 39.210 [29.389, 49.030] |
| HALF4 | P1 | 16 | 38.303 [27.940, 48.666] |
| GROW | P1 | 16 | 37.633 [27.165, 48.101] |
| N006 | P2 | 16 | 47.271 [45.932, 48.610] |
| HALF2 | P2 | 16 | 47.611 [46.444, 48.778] |
| HALF4 | P2 | 16 | 47.559 [46.389, 48.730] |
| GROW | P2 | 16 | 47.563 [46.393, 48.733] |

## Decision after the finite diagnostic campaign

| Idea | Decision and evidence |
|---|---|
| Staged public-tree growth | Advance to whole-game handoff testing. Four cheap growth passes helped the hardest early example; results vary across PBSs. |
| Probe every frontier with extra local solves | Park for now. The probe cost 27-43 seconds per tested root and generally did not beat cheaper reach selection enough to justify it. |
| Expand complete sets of opponent replies | Mixed results: better on two easier examples, worse on the hardest one. Retain as a possible allocation variant. |
| Compress negligible private-hand chance mass | Useful for selected complete tails: 21 remaining raises, 33/16 retained hands, 140 seconds, conditional gap bound 0.00784 pp. Not deployed in the handoff comparison. |
| Treat local convergence as global strength | Rejected. Exact conditional BR checks and the belief-sensitivity diagnostic show why whole-game evaluation remains necessary. |

For clarity, HALF0 is belief-dependent: it mixes immediate CALL with the best one-action choice against an assumed subsequent CALL. It has no learned residual, but it still uses the PBS and compatible-hand probabilities.

The selected follow-up uses N006/HALF2/HALF4/GROW suffixes under the same N006 opening and fixed D1(N006). GROW has four 64-update selection passes, 10% added-edge budget, then a fresh 512-update final solve; the selected block is retained through play. Twenty-one local correctness tests plus three cache-merge tests pass, and an actual GPU whole-game smoke passed. The 64-stream-per-seat schedule is fixed before the fresh streams are examined. Pilot streams 0-15 are reported separately from fresh streams 16-63.

The initial 16-stream handoff study did not establish a whole-game improvement. Even a positive follow-up would still require an own-attacker assessment. A suffix-only test also leaves the opening optimized for its original continuation; it does not test a fully retrained opening/suffix system.

Progress is saved per trajectory, displayed on localhost:18810, and appended to this log every 16 scheduled streams. The small Markdown/figure files are synchronized to the laptop every five minutes. On completion, the coordinator reuses only verified compatible missing attacker-cache rows, then resumes the preserved N006 precision worker. Original models, scoring records and resumable training state remain intact.

### 07:14 UTC

Progress: 32 matched streams scheduled per seat. Fixed D1(N006); no own-attacker claim.

| Suffix | Seat | N | Win % [descriptive 95% CI] |
|---|---|---|---|
| N006 | P1 | 32 | 38.158 [31.926, 44.390] |
| HALF2 | P1 | 32 | 38.877 [32.963, 44.791] |
| HALF4 | P1 | 32 | 38.374 [32.608, 44.140] |
| GROW | P1 | 32 | 37.940 [32.099, 43.782] |
| N006 | P2 | 32 | 47.953 [47.160, 48.746] |
| HALF2 | P2 | 32 | 48.123 [47.416, 48.830] |
| HALF4 | P2 | 32 | 48.097 [47.387, 48.808] |
| GROW | P2 | 32 | 48.099 [47.389, 48.809] |

### 09:31 UTC

Progress: 48 matched streams scheduled per seat. Fixed D1(N006); no own-attacker claim.

| Suffix | Seat | N | Win % [descriptive 95% CI] |
|---|---|---|---|
| N006 | P1 | 48 | 36.756 [31.484, 42.029] |
| HALF2 | P1 | 48 | 38.747 [34.322, 43.173] |
| HALF4 | P1 | 48 | 38.267 [33.909, 42.626] |
| GROW | P1 | 48 | 37.968 [33.564, 42.373] |
| N006 | P2 | 48 | 47.926 [47.343, 48.508] |
| HALF2 | P2 | 48 | 48.039 [47.507, 48.571] |
| HALF4 | P2 | 48 | 48.022 [47.488, 48.556] |
| GROW | P2 | 48 | 48.023 [47.489, 48.557] |
