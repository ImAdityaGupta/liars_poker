# Showdown 2v2: how the policy plays

**Policy:** the 2v2 neural average policy, O4 snapshot at update 4,250. Exported to
`artifacts/showdown_web_20261028/2v2/00004250i/average_policy`.
**Game:** six ranks, four suits, two cards each. P1 opens. With four cards in play,
full houses cannot happen, so 39 of the 69 claims are legal.
**Strength:** P1 wins 50.37% in self-play. Against its own D1 attacker, the
[tracker](../explainers/showdown_rank6_progress.md) gives P1 50.01% and P2 49.35%, a 0.64-point gap.

**Method.** Everything here is exact over deals. I enumerated the self-play tree,
dropping public histories whose joint reach is below 1e-7. The remaining histories
cover 99.96% of rounds. Hand strengths, posteriors and the pseudo-policy scores
are computed on that tree. The D1 numbers use the exact depth-one responder
(`LimitedBestResponse`, depth 1), not sampled games.

Claim names: H6 = "a 6 exists", P5 = a pair of 5s, 2P63 = sixes and threes,
T5 = trips, Q5 = quads.

## The strategy in a few lines

1. **Only two things about a hand matter: a pair, or a 6.**
2. **Open with a high card,** usually your own 6 or 5, otherwise a bluffed H6 or H5.
3. **Answer by pairing what the opponent named.** If you hold their rank, claim the pair
   (H6 → P6, H5 → P5). Otherwise claim your own pair, or your own higher high card.
4. **With none of those, call,** even when the claim is more likely true than not.
5. **Later, keep building on ranks that have been named,** usually by adding your
   other card (P6 → 2P6x) or your pair (P5 → T5). The alternative is calling.
   Mixes near 50/50 at these points look like indifference.
6. **From the third claim on, more than 80% of decisions are calls.**

## What a hand is worth

Win probability with each hand in self-play:

| Hand | As P1 | As P2 |
| --- | ---: | ---: |
| 66 | 94% | 92% |
| 55 | 85% | 89% |
| Low pair (11–44) | 72% | 74–76% |
| 6 and another card | 63–64% | 57–60% |
| 5 and a lower card | 38% | 41–42% |
| Two cards from 1–4 | 37–38% | 37% |

The ranks of a non-pair without a 6 barely matter. 12 and 34 are worth the same.
A 5 helps only slightly, and mostly as P2, where it can pair an H5 opening.
High-card claims beyond "6 exists" don't decide many rounds.

## Opening (P1)

| Hand class (share of deals) | Opening |
| --- | --- |
| 66 (2%) | H6 98% |
| 55 (2%) | H5 92% |
| Low pair (9%) | own pair 36%, own high card 26%, H5 18%, other high cards |
| 6 + other (29%) | H6 96% |
| 5 + low (23%) | H5 80%, H6 10% |
| Two low (35%) | **H6 55%, H5 33%** (bluffs) |

- **95% of openings are high cards:** H6 51%, H5 34%. Pairs make up 5%.
- **27% of openings are false.** Almost all of those are H6 or H5 opened from two low cards.
- **Strong hands hide.** 66 and 55 open H6 and H5, the same as any hand with a 6 or 5.
  Only low pairs sometimes show their pair, and they mix it with their own high card and H5.

## First response (P2)

**Against H6** (51% of rounds). The claim is true about 60% of the time from P2's
point of view:

| P2 holds | Response |
| --- | --- |
| A 6 (incl. 66) | P6 100% |
| Any other pair | own pair 100% |
| 5 + low | call 99% |
| Two low | call 88%, P6 10% |

P2 calls H6 even though it is usually true, because no raise is supported by its
cards. This forced call is why bluffing H6 pays for P1.

**Against H5** (34%):

| P2 holds | Response |
| --- | --- |
| 6 + other | H6 100% |
| 66 | H6 69%, P6 31% |
| 5 + low, or 55 | P5 88–100%, H6 11% |
| Low pair | own pair 99% |
| Two low | call 57%, H6 15%, P5 9%, own pair 7% |

**Against the rare low high-card openings (H1–H4).** P2 almost never calls. It
answers H6 with any 6 and H5 with any 5, and two-low hands bluff H6 or H5 (about 39% each).

## P1's second decision

| History (reach) | P1 holds | Play |
| --- | --- | --- |
| H6, P6 (17%) | 6 + x | 2P6x ~60% (x = its other card), call ~40%; 56 calls 95% |
| | 66 | T6 100% |
| | no 6 | call 100% |
| H5, H6 (14%) | 5 + x | call 52%, pair of its own other card ~40%, P5 ~10% |
| | two low (it bluffed H5) | pair of one of its own cards 66%, call 20%, P5 9% |
| | any pair | own pair 100% |
| H5, P5 (8%) | 5 + x | call 51%, 2P5x ~49% |
| | 55 | T5 100% |
| | no 5 | call 100% |

Here the claim against P1 is usually true, about 85% of the time when P1 holds the named
rank. The policy therefore mixes calling with a one-card-short raise built from its own
other card. Both win roughly the same, so the ~50/50 splits look like indifference.

## Later play and how rounds end

| Decision | Call rate | Claims that are false when made |
| --- | ---: | ---: |
| Opening | — | 27% |
| First response | 39% | 35% |
| P1's second decision | 54% | 59% |
| P2's second decision | 82% | 59% |
| Later | 91% | 53% |

- **Rounds are short:** 39% end at the first response, 33% after two claims and 23%
  after three. Only 5% go further.
- **Later raises follow the same idea.** They stack on a rank you hold that the
  opponent named (H5 H6 P5 → T5 with 56), or add your other card to a pair (→ 2P).
  A trips claim over your own pair is almost always called. The policy believes it
  is a bluff and doesn't answer with quads.

| Claim that gets called | Share of rounds | Turns out true |
| --- | ---: | ---: |
| Pair | 43% | 47% |
| High card | 42% | 64% |
| Two pair | 9% | 18% |
| Trips | 6% | 52% |
| Quads | 0.5% | 7% |

Calls of high cards lose 64% of the time. These are the forced calls above.

## Testing this with a pseudo-policy

`scripts/showdown_pseudo_2v2.py` writes the description above as rules:

- **Opening:**
  - hold a 6 → H6;
  - hold a 5 → H5 (H6 15% in the mixed version);
  - low pair → own pair 40%, own high card 30%, H5 30%;
  - two low → H6 / H5, 60 / 40.
- **Every later decision:**
  1. **Belief.** Assume the opponent holds one card of each rank in their latest claim.
  2. **Supported raise.** If a legal claim is true from your cards plus that believed card, make it. In the first response that means your top high card if one qualifies, otherwise the cheapest such claim.
  3. **Otherwise call when the claim is probably false.** Discount opponent hands without a named rank by 0.55 on the first response and 0.1 later, and call below 66%. The mixed version bluffs 15% here on the first response, split between pairing the opponent's rank and the cheapest raise.
  4. **Otherwise semi-bluff** the cheapest claim one card short. The pure version always does this; the mixed version mixes it 50/50 with calling.

Scores: TV distance is the reach-weighted total-variation distance from the policy along
the policy's own tree. "Against the policy" is exact head-to-head play.

| Player | Distance from policy | P1 vs policy | P2 vs policy | P1 vs own D1 | P2 vs own D1 | D1 gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Trained policy | — | 50.37% (self-play) | 49.63% (self-play) | 50.01% | 49.35% | 0.64% |
| Pure rules | 18.7% | 49.39% | 49.43% | 28.4% | 30.6% | 41.0% |
| Mixed rules | **14.4%** | **49.25%** | **49.21%** | 42.7% | 41.2% | 16.1% |

The trained policy's D1 row comes from the tracker (sampled, 1,048,576 games/seat).
The pseudo-policies' D1 rows are exact. The mixed rules' distance from the policy is
11% at the opening, 14% at the first response, 20% at P1's second decision and 16% later.

**What this shows:**
- **The description captures what the policy does.** Against the trained policy, the
  rules lose only about 1.1 points as P1 and 0.4 as P2. Most of the remaining distance
  comes from 50/50 mixes where the rules pick one side.
- **It does not capture how the policy stays unexploitable.** Rules make each claim tell
  you the hand: under the pure rules, P6 always means "I hold a 6". D1 punishes this by
  41 points, and the policy's main mixes recover only 25 of them.

I swapped the mixed rules in for one stage at a time and kept the policy elsewhere.
The policy is trimmed at 0.2% there, which gives a 0.19% baseline. Every stage leaks:

| Rules used at | P1 vs D1 | P2 vs D1 | Gap |
| --- | ---: | ---: | ---: |
| Nowhere (trimmed policy) | 50.23% | 49.58% | 0.19% |
| Opening only | 47.38% | 49.58% | 3.0% |
| First response only | 50.23% | 46.03% | 3.7% |
| P1's second decision only | 45.35% | 49.58% | 5.1% |
| Third claim onward only | 49.05% | 42.55% | 8.4% |
| Everywhere | 42.71% | 41.22% | 16.1% |

Several variants didn't help, so they are not in the final rules:
- treating a claim as credible when it is true for the opponent, not just when it names a rank they hold;
- preferring to stack on a named rank;
- a minimum truth chance for semi-bluffs;
- disguising supported raises with the cheapest alternative, which cost 2–3 points against D1.

## Side finding: most of the policy's D1 gap is tiny-probability noise

The trained policy's actions below a probability floor were removed and each row
renormalized. Exact D1 against the result:

| Floor | P1 vs D1 | P2 vs D1 | Gap |
| ---: | ---: | ---: | ---: |
| 10% | 46.61% | 46.77% | 6.6% |
| 5% | 47.54% | 48.47% | 4.0% |
| 2% | 48.81% | 49.15% | 2.0% |
| 1% | 49.74% | 49.32% | 0.95% |
| 0.5% | 50.21% | 49.52% | 0.27% |
| 0.2% | 50.23% | 49.58% | 0.19% |
| 0.1% | 50.24% | 49.59% | **0.17%** |
| 0.01% | 50.17% | 49.45% | 0.37% |
| 0.001% | 50.06% | 49.40% | 0.54% |

- **Toward zero floor, the gap rises to the tracker's 0.64%.** Exact D1 agrees with the sampled evaluator.
- **About 0.4 points of the policy's measured gap is spread over actions it plays less than 0.1% of the time.** Removing them makes it harder for D1 to exploit.
- **Its real mixes, the 1–20% ones, do matter.** Removing everything below 2% triples the gap compared with the untrimmed policy.
- **Possible practical use:** trimming at 0.1–0.2% could improve played policies, such as Bluffy's 2v2. This is only measured against D1, and a stronger attacker could find something in the trimmed policy.

## Reproduce

```
python scripts/analyze_showdown_2v2_policy.py hands classes stats trim ablate --out docs/data/showdown_2v2_policy_analysis_20261030.json
python scripts/analyze_showdown_2v2_policy.py nodes          # per-hand strategy at the most-reached histories
python scripts/showdown_pseudo_2v2.py --mixed --out docs/data/showdown_2v2_pseudo_mixed_20261030.json
python scripts/showdown_pseudo_2v2.py --out docs/data/showdown_2v2_pseudo_pure_20261030.json
```

Run them one at a time. The tree and the D1 caches use several GB of memory.
Shared tools: `scripts/showdown_policy_tools.py`.
Data: [analysis](../data/showdown_2v2_policy_analysis_20261030.json),
[mixed rules](../data/showdown_2v2_pseudo_mixed_20261030.json),
[pure rules](../data/showdown_2v2_pseudo_pure_20261030.json).
