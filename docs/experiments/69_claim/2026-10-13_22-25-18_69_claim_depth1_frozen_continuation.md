# 69 claims: depth-one search with a frozen-responder value

## Purpose

Test whether a cheap learned continuation makes depth-one search a useful
best-response evaluator. The opponent is June's saved 240-minute policy J.
Its saved action-conditioned fitted responder B discovered exploitability
0.19166 after five measured GPU training minutes. That result is a reference,
not an exact oracle. This pilot runs on the evaluator's otherwise idle A4000;
the 5090's policy-training queue and the existing CPU matches continue.

## What the value network learns

Freeze J and B. A separate pair of 512-by-512 MLPs predicts signed terminal
return from following B, given the responder's hand, public history and seat.
Generate prefixes with a 40% uniform exploration mixture at own decisions.
At each reached own decision, cut the prefix with probability 0.35. From that
state onward, use B greedily and J's fixed probabilities until the game ends.
The label is the resulting +1 or -1 return. Each sampled root supplies at most
one label. Prefixes ending before the cut contribute no label. Neither predictor
receives the opponent's actual hand. Prefix exploration never occurs after
the labelled state. Separate simulated trajectories supply validation data.

Fit for five wall minutes, with 500,000 replay rows per seat, batch 4096 and
50 optimizer steps per seat after each collection of 1,024 root deals. Adam's
learning rate follows a cosine from 1e-3 to 1e-4 over the fit. Save small value
models and ample timing/loss/validation logs. Actor B's weights stay frozen.
The replay data and value fit stay on the evaluator; no large transfer is needed.

## Search and comparisons

Compare B, depth one with CALL at the leaf, and depth one with the fitted value.
Depth one expands our candidate action and the opponent's reply. Continuing
replies use the learned value of B at the next own decision, with exact CALL
value as a floor. CALL actions and the opponent's conditional hand beliefs
are calculated exactly. The playing search responder replans at every decision.
The 69-claim search uses histories wider than 64 bits; a compatibility fix and
comparison against the scalar evaluator check this representation.

The GPU smoke measured about 0.12 seconds per learned-search game. The pilot
therefore targets 2,000 independent games per seat and arm, with a ten-minute
evaluation cap checked after complete paired groups and intermediate results
saved throughout. Sample own hands with
their exact deal probabilities, integrate the opponent's hand through its
posterior, and sample opponent replies. Terminal scores are posterior expected
outcomes, rather than outcomes for one sampled opponent hand. All arms share
own-hand draws and action uniforms, with separate seat streams. Save every score.
Intervals use empirical score variance, and paired improvements use variance
of arm differences. Values used to plan are never reported as achieved returns.

## Interpretation

- Better achieved return than B supports spending a little compute on local
  improvement. Better return than the CALL-leaf control supports learned leaves.
- A worse result may reflect value extrapolation or calibration errors; low
  validation MSE alone does not establish good action selection.
- A wide paired interval leaves quality unresolved. This first run primarily
  establishes correctness, throughput and whether a larger evaluation is cheap.
- The resulting score is discovered exploitability of J, with Monte Carlo
  uncertainty. It does not certify the true best response or equilibrium play.

## Operations and results

Runner: `scripts/run_cfr_plus_69_depth1_value_pilot.py`.
Output: `artifacts/cfr69_depth1_value_pilot` on evaluator instance 55757521.
Progress and paired scores appear on the existing dashboard at port 18782.
Source responder is only 3.6 MB. The pilot uses two Torch CPU threads; expect
well below 16 GB VRAM and below 10 GB host RAM, with cache limits. Actual
resource use and seconds per game are recorded by the pilot.

Three correctness tests passed: fitting leaves actor B frozen, an oracle-CALL
value matches the existing depth-one search, and high-bit 69-claim histories
match scalar opponent queries. Six existing LR-screen tests also passed.
The A4000 smoke completed both seats and all three responders with finite
scores; its two-game outcomes are not evidence of quality. It took 0.53 seconds
to score the paired group, including 0.46 seconds for the learned search.

### Completed results

Completed 13 October at 21:42 UTC. Value fitting took 300.46 wall seconds;
the comparison took 423.52 seconds and reached all 2,000 games per seat.
Peak allocated GPU memory was 0.374 GiB; peak process RAM was 4.71 GiB.
The existing CPU policy-match queue continued throughout.

| Responder against J | First-seat win | Second-seat win | Discovered exploitability [95% CI] | Total scoring time |
| --- | ---: | ---: | ---: | ---: |
| Frozen fitted B | 0.60747 | 0.60973 | 0.21720 [0.19619, 0.23821] | 5.51s |
| Depth one, CALL leaf | 0.63126 | 0.63223 | 0.26349 [0.24210, 0.28488] | 13.60s |
| Depth one, learned leaf with CALL floor | 0.62449 | 0.63876 | 0.26325 [0.24173, 0.28478] | 391.08s |

![Achieved scores and scoring cost](../../figures/cfr69_depth1_value_results.png)

Higher discovered exploitability means a stronger responder, not a worse
responder. The left panel shows achieved returns from full games, not the
value network's optimistic search predictions. The right panel shows that
the learned leaf costs about **29 times as much as the CALL control** here.
Both axes use logarithmic scales; all displayed scores and interval endpoints
are positive.

The paired learned-minus-fitted improvement is **0.04605**, with 95% interval
**[0.02321, 0.06889]**. However, learned-minus-CALL is **-0.00024**, with
interval **[-0.02119, 0.02071]**. The search improves on the saved fitted actor,
but this experiment gives no evidence that learned continuation is responsible:
the cheap CALL-leaf search does just as well. It also does not establish
equivalence; a smaller difference in either direction remains possible.
CALL-minus-fitted is 0.04629 [0.02642, 0.06616], so its improvement over B
also survives a paired comparison.

The fitted actor's historical 0.19166 lies inside its new interval. The
new 0.21720 point estimate therefore does not establish a disagreement with
the June evaluation. More importantly, J is demonstrably vulnerable to the
CALL-leaf search: its achieved score is about 0.2635, with Monte Carlo lower
endpoint 0.2421. This is evidence about a fixed responder, not an exact BR
certificate or a bound with uncertainty removed.

### Did the value network learn?

![Held-out value fitting](../../figures/cfr69_depth1_value_validation.png)

The final held-out MSEs were 0.88337 and 0.85877. A constant prediction equal
to each validation set's mean return would give 0.94666 and 0.93150,
respectively, because labels are signed terminal returns. The network reduces
this simple baseline error by about 6.7% and 7.8%. The graph shows that it
learns some signal, but this does not translate into better achieved search
returns. These labels contain outcome noise, and validation follows explored
prefixes rather than every state selected by search. We cannot infer a
search-quality ceiling from this MSE.

The learned search spent 391 seconds scoring; recorded network-query time
was only 7.61 seconds. That timer does not cover all search work, so it is
not a complete profile, but the observed cost cannot be attributed just to
the GPU forward passes. Search, belief handling and leaf bookkeeping need
profiling before scaling this implementation.

### Takeaways

- Depth-one CALL-leaf search is a useful, cheap control on this 69-claim policy.
- The learned leaf has not earned its extra cost. Improving on B alone would
  have given a misleadingly positive conclusion without the CALL control.
- The value fit is not completely failing, but its modest predictive signal
  is insufficient evidence of better planning. More fitting could help;
  it has not been tested here.
- This is one opponent and one fit seed. Do not generalize it to newer policies
  or rule out learned continuation generally. Retain the models and raw scores
  if a later, better-trained value needs the same comparison.

Local raw results: `artifacts/cfr69_depth1_value_pilot/{summary.json,training.jsonl,games.jsonl,run.log}`.
Compact results: [saved summary](../../data/cfr69_depth1_value_results_20261013.json).
Figures can be regenerated with `scripts/plot_cfr_plus_69_lr_and_value_results.py`.
