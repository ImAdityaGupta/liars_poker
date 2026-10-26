# 69 claims: top-ten selective P2 attacker against M08

**23 October 2026.** We tested whether searching ten P2 raises at the first reply attacks the complete M08+B P1 policy more strongly than a fresh receding depth-one P2 responder, and whether replacing the search's final forced-Call leaf with a sampled B continuation helps. The resumable third-decision meta run was paused at M03, 40/200 roots while this used the 5090, then resumed from its saved status. The VM was not stopped.

## Attacker and leaf values

The [evaluator](../../../scripts/evaluate_cfr69_m08_top10_b_leaf.py) uses M08's saved P1 opening and first-response tables, then B at later P1 decisions. At P2's first reply, depth-one values rank legal raises; the ten highest-ranked raises receive a depth-two search. P2 can still Call or take its original depth-one action. All later P2 decisions in the *played policy* use the same receding depth-one responder in all three arms.

The two depth-two arms differ only when P2's **second planned raise** is followed by another P1 raise:

- **Call leaf:** value P2 calling that last P1 claim, exactly.
- **B leaf:** estimate the return when both players follow B from there, using four independent sampled continuations for each compatible private-hand pair. At that P2 information set the planning value is the better of B continuation and exact Call, **after weighting over possible P1 hands** with M08's prior actions and card-removal factors. Thus P2 does not choose separately for each hidden P1 hand.

These B values are planning estimates. The resulting whole-game attacker still uses receding depth one after its first P2 decision. Four rollouts per pair can introduce action-selection noise; whole-game scores measure the policies actually played. This is a bounded, selective attack, not a full depth-two best response or an exploitability certificate.

The search applies to M08 opening claims 8–11, the claims individually reached at least 2% of the time. Together they account for **90.847%** of M08 opening mass. There are 501 distinct eligible `(opening claim, P2 hand)` states in the large matched sample. All three arms use the same deals and random draws; the confidence intervals for differences use per-game paired outcomes.

## Results

The 512-game smoke identified 253 eligible states and took **5.2 minutes** for search plus scoring, with about 188 million B rollout rows. It was too small to estimate attack quality precisely. We preserved its [metrics and choice caches](../../../artifacts/cfr69_m08_top10_b_leaf_20261023/full512/) and reused those choices in a 131,072-game run. The larger run found 501 eligible states, searched the missing states, and took another **5.0 minutes** after its baseline game pass. Its new search used about 162 million B rollout rows; the B rollout kernel took 173 seconds. These timings show that B continuation is practical for this first-reply test on the 5090.

| P2 attacker | P1 win rate, 131,072 games | Paired P1 change versus depth one, percentage points |
| --- | ---: | ---: |
| Fresh receding depth one | **48.8042%** [48.5598%, 49.0486%] | — |
| Top ten, Call leaf | **48.5837%** [48.3379%, 48.8295%] | **−0.2205** [−0.3066, −0.1344] |
| Top ten, B-or-Call leaf | **48.5899%** [48.3441%, 48.8358%] | **−0.2142** [−0.3066, −0.1218] |

The B leaf changed only **8 of 501** saved opening replies relative to the Call leaf. Its paired P1 change relative to the Call leaf was **+0.0063 percentage points**, interval **[−0.0272, +0.0397]**. There is no evidence that B continuation strengthened this attacker. The top-ten Call-leaf arm, however, found a measurable additional P2 gain over receding depth one on this selected opening-claim mass. The intervals condition on the attackers built from their planning values; they describe sampled game outcomes, not uncertainty from the four-rollout B leaf estimates.

The large-run [metrics](../../../artifacts/cfr69_m08_top10_b_leaf_20261023/full131072/metrics.json), [Call-leaf first choices](../../../artifacts/cfr69_m08_top10_b_leaf_20261023/full131072/call_first_choices.npy), [B-leaf first choices](../../../artifacts/cfr69_m08_top10_b_leaf_20261023/full131072/b_first_choices.npy), and log are copied to the laptop. The three metric/choice files have SHA-256 hashes matching the VM originals. The experiment adds an evaluation attacker, not a new trained P1 policy. The prior [leaf cost pilot](2026-10-23_04-12-00_69_claim_attacker_leaf_continuation_cost_pilot.md) explains the search and continuation timing estimates.
