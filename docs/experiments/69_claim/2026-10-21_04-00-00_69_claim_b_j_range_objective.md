# 69 claims: B/J-conditioned objective at 200 guarded response roots

**Completed:** 21 October 2026 on the existing RTX 5090 VM. The run is complete; the VM remains running. Results and 200 saved root policies are in `artifacts/cfr69_range_mixture_guarded_20261021/` on the VM. The [dashboard](http://127.0.0.1:18786/) displays this run.

## Change tested

P1 opens with P22, uses a saved LP response at the same 200 first-response public roots as the [200-root baseline](2026-10-21_00-56-00_69_claim_panel200_first_only_lp.md), and follows B elsewhere. All 200 roots were re-solved using their existing continuation-value columns. The per-P2-hand guard and B-reference outside values retained the original full-support counterfactual weights. Only the LP objective changed: within each observed first-raise root, it weighted P2 hands by a 50/50 average of the B-conditioned and J-conditioned hand ranges. The first 100 roots used the existing seven-option menu; roots 101–200 used the four-option first-only menu. No continuation rollouts were recomputed.

## Whole-game results

Scores are **P1 win probabilities**. Fixed-opponent evaluations used 16 × 8,192 games per policy; each policy's own fresh approximate depth-one responder used 64 × 16,384. Differences and approximate 95% game-sampling intervals use paired deals.

| P2 opponent | Original 200-root LP | B/J objective LP | P1 change, percentage points |
| --- | ---: | ---: | ---: |
| Fixed B | 49.2557% | **49.7628%** | +0.5071 [+0.4178, +0.5964] |
| Fixed J | 52.3085% | **53.1156%** | +0.8070 [+0.7453, +0.8687] |
| Each policy's own corrected fresh depth-one responder | 41.9388% [41.8665, 42.0111] | **43.8331%** [43.7496, 43.9167] | **+1.8943 pp** [+1.8178, +1.9708] |

The objective improved its measured result against B, J, and a fresh policy-specific depth-one responder. The D1 comparison uses matched deals and streams, although each P1 policy gets its own responder. Mean total-variation distance from the saved 200-root response policy, averaged equally over roots and P1 hand rows, was 0.216, so this was a material policy change. These responders are approximate attacks, not exact best responses; the intervals describe game-sampling error, not uncertainty in constructing them. The old 49.7467% and 49.2825% figures used a responder whose lookahead bypassed saved P1 response rows; they are withdrawn. Fixed B and J results above are unaffected.

The per-hand guard only covers the finite continuation menu and estimated leaf values. It does not constrain the fresh whole-game depth-one responder. The corrected evaluation shows an improvement against all three measured opponents relative to the original 200-root LP. However, the 50/50 policy's 43.8331% against its own depth-one responder is still below the 45.9225% of P22 followed by B. These are approximate attacks, so the result does not establish lower exploitability. A broader frozen attacker bank remains useful for policy selection; the [B-continuation attacker plan](2026-10-21_03-54-50_69_claim_b_continuation_attacker_plan.md) describes one such test.
