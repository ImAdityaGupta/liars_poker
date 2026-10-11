# 30-claim: search at play time (depth-limited re-solving)

**Status: planned (5 October 2026). Run after Stage 1 of the [18-claim search experiment](../18_claim/2026-10-05_04-00-00_18_claim_search_at_play_time.md).** Background: [search at play time](../../explainers/search_at_play_time.md).

**Gate from the 18-claim pilots:** unsafe D=2 search raised B2 exact exploitability from 0.02296 to 0.17799. The corrected BR-value gadget lowered it to 0.02009, a 12.5% improvement on that one blueprint. The gadget is not proven safe under nested depth-limited re-solving. Do not transfer U. Test the BR-value gadget on another 18-claim blueprint and validate learned leaves and the responder before any 30-claim search evaluation.

## Summary

- **Question.** Does adding re-solving at play time, with no extra training, lower the exploitability of our best 30-claim policies? How does the gain compare with what more training buys?
- **What changes from 18 claims.**
  - There are 2³⁰ public states, so the search player can't be tabulated. It **re-solves on demand**, whenever the evaluator asks what it would do.
  - The σ-continuation leaf values can't be computed exactly either. A **leaf value network** is trained on σ's self-play instead.
  - Exploitability is measured with our **precise depth-2 responder**, paired with the base policy's existing precise shards.
- **What 18 claims decides first:**
  - whether the BR-value gadget's B2 gain holds on another 18-claim blueprint;
  - whether learned leaves are good enough;
  - whether the depth-2 responder measures search players as reliably as it measures networks.

## Base policies

Local copies are under `artifacts/cfr_plus_30_claim_first_run/r5_s4_h3_hp2ptq_ss___20261003-103800/`. Precise depth-2 numbers, 60,900 games per seat:

| Base | Policy | Depth-2 exploitability | Player 1 / player 2 responder |
| --- | --- | ---: | --- |
| **W2048-1140** | `w2048/1140m/average_policy` | **0.0170** ± 0.0053 | 0.5102 / 0.5068 |
| W512-1440 | VM: `main_20261003/w512/snapshots/1440m/average_policy` | 0.0253 ± 0.0052 | 0.5164 / 0.5088 |

W2048-1140 is the best policy we have. W512-1440 is a second, weaker level to see whether gains depend on σ's quality, as the 18-claim ladder will show.

## The search player at 30 claims

It uses the same algorithm as at 18 claims, from the same code (`resolve_dense.py`, generic over the spec), except for the following.

**1. Leaf values from a network.** V_σ(history) outputs a **35 × 35 matrix**: the probability that the player to act wins if both players play σ from here, for each pair of hands.
- **Data:** σ self-play on the GPU. Each visited state contributes the eventual outcome for the pair of hands actually dealt, with a masked MSE loss on that one entry.
- **Coverage:** leaves lie a few actions *off* σ's usual paths, both because the searcher considers every claim and because best responders play differently from σ. So at each decision, with probability 0.15, a uniformly random legal claim replaces σ's choice. σ's continuation value from a state doesn't depend on how the state was reached, so these states are still valid training data.
- **Size:** 1,024 × 1,024 × 3 layers, input = 30 history bits. Train for about 1 GPU-hour per base and warm-start the second base from the first.
- **Validation:**
  - held-out Monte Carlo values at 2,000 random states, 2,000 rollouts each;
  - the same network design trained at 18 claims, compared with exact tables. That is variant LN in the 18-claim doc.

**2. On-demand nested re-solving.** The search player answers "what are your action probabilities for all 35 hands at state `hid`?":
- first make sure every searcher decision on the path to `hid` has been re-solved, earliest first, to get the searcher's own range and, for a gadget, the opponent's alternative values;
- then re-solve at `hid`.

Results are cached by `hid`; the path is unique, so the cache is exact.

**3. Wired into the batched responder.** [`BatchedLimitedBestResponse`](../../../liars_poker/algo/br_limited_batched.py) already collects every opponent state its search will query before searching, then makes a few large batched calls. Here those calls go to the search player:
- re-solves are grouped by number of claims (ancestors first), then by last claim (shared tree shape);
- each group runs as one GPU batch.

Only the search player's own decisions are re-solved. The responder never queries the search player anywhere else.

**Settings:**
- a gadget mode selected after further 18-claim screening;
- D = 2;
- 500 CFR+ iterations, or what Stage 2 at 18 claims supports.

The subgames are larger than at 18 claims: up to about 400 leaves × 35 × 35 hand pairs, so roughly 0.5 GFLOP per re-solve, about 1 ms each when batched in the thousands.

## Measurements

1. **Exploitability with the depth-2 responder, paired with the base.**
   - Use the same shards, sweeps and random inputs as the base's precise screen.
   - Paired difference = search − base, per seat.
   - Paths diverge once the search player acts differently, so pairing helps less than across networks.
   - **Screen** first with 6 shards per seat (12,180 games, about ±0.011), then all 30 if the screen shows a gain.
2. **Head-to-head against σ:** the search player against the base network in both seats, stratified scoring with terminal belief averaging, 60,900 games per seat. Positive means search beats its own blueprint.
3. **Depth-3 responder on 6 shards,** if the 18-claim calibration shows d=2 under-measures search players.
4. **Cost:**
   - re-solves per shard, with the cache hit rate;
   - GPU milliseconds per re-solve;
   - wall time per shard;
   - the leaf network's validation error.
5. **How much search changes play:** total-variation distance from σ at the states the responder visits, and how often the call decision changes.

## How to read the results

| Observation | Meaning |
| --- | --- |
| W2048-1140 drops from 0.017 to well below 0.01 | Search is the cheapest large gain available. Make it the default way to play and report, and evaluate future training runs both with and without it. |
| Gain similar to, or smaller than, W2048 against W512 (about 0.005–0.008) | Useful but modest; training improvements still matter more |
| Gain larger at W512-1440 than at W2048-1140 | As at 18 claims: search repairs a worse σ more. That also suggests a weaker, faster-trained σ plus search might be competitive. |
| Head-to-head clearly positive but exploitability unchanged | Search improves play against σ, but a best responder finds new weaknesses beyond the horizon. Try multi-valued leaves (ML) or D = 4. |
| Leaf network validation error large relative to the expected gain | Fix the leaves first: more data, a wider network, or more exploration |

## Cost and order

1. **Leaf network:** about 1 GPU-hour per base, plus validation. It can start as soon as the 18-claim LN variant shows the design works.
2. **Timing:** one d=2 shard with the search player measures the re-solves per shard. Plan the rest from that. If one shard costs more than about 30 GPU-minutes:
   - cache across shards of the same base;
   - pre-solve the first few levels once, since every shard shares them;
   - or drop to 300 iterations if the 18-claim I100/I2000 results allow it.
3. **Screen** on W2048-1140 (6 shards per seat), then the full 30 shards, then W512-1440.

## Implementation notes for Codex

- **Leaf data generator:** reuse the GPU traversal's batched σ queries. Record (history, actor's hand, opponent's hand, outcome for the actor) at every state visited. Keep about 50M records per base on CPU, which at 30 claims is about 4 GB in packed form.
- **Search player:** a `ResolvingPolicy` class wrapping:
  - σ (opponent model and range updates);
  - the leaf network;
  - the subgame solver from `resolve_dense.py`;
  - an LRU cache keyed by `hid` holding the root strategy (35 × 31), the searcher's range, and any gadget alternatives for the next decision.

  It exposes the batched probability interface `BatchedLimitedBestResponse._fetch` expects, so the responder needs no changes beyond accepting the new opponent type.
- **Exactness check:** run the same `ResolvingPolicy` at 18 claims with exact leaf tables. It must reproduce the 18-claim builder's dense table at every queried state, to within 10⁻⁶.
- **Driver:** extend [`evaluate_cfr_plus_30_precise.py`](../../../scripts/evaluate_cfr_plus_30_precise.py) with `--opponent search --leaf <path> --mode <U|Ssigma>`. Write results next to the base's precise shards with a `search_` prefix, so the existing paired report finds both.
- **Outputs:** `artifacts/cfr_plus_30_search_at_play_time/main_<date>/`: the leaf networks, validation JSON, shard results and timings.
