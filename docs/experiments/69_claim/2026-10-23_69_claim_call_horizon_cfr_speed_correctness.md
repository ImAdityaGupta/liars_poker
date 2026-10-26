# CFR+ speed and correctness for later Call-horizon roots

**23 October 2026.** This is a local-solver benchmark, not a whole-game policy evaluation. It reuses 12 saved third-decision public histories from the M08 Call-horizon LP run. The earlier P1 reach, B reference rows, hand-pair chance weights, exact Call payoffs, and P2's legal one-step replies match that experiment. No new LP was run. The saved LP timings and rows provide a historical comparison.

## What was solved

At a root, P1 chooses Call or a higher claim separately for each P1 hand. P2 has an opt-out action at each P2 root hand, with payoff equal to P2's exact Call-horizon best response to B, or may enter and choose Call or a higher reply at each resulting P2 infoset. A P2 raise ends the *local* game at P1 Call. CFR+ updates P1, P2's root choice, and P2's leaf replies; it returns the average P1 strategy. This root gadget guarantees that the exact equilibrium value is at least B's local value. A finite-iteration strategy has only the measured approximate guarantee.

The audit computes exact best responses to both players' returned average strategies in this finite local game. Its duality gap is an actual local-game bound, not an iteration residual. A separate per-P2-hand check reports the worst improvement relative to B. A small-game test enumerates pure P1 replies and compares the audit with direct best-response enumeration; another verifies that B attains the gadget floor. Both pass.

## Timing and convergence on the 5090

The first 100-update root included CUDA warmup; subsequent 100-update roots took about 0.13 seconds each. The table reports means over all 12 roots, including that warmup.

| CFR+ updates per root | Mean solver time | Mean local duality gap | Largest local duality gap |
| ---: | ---: | ---: | ---: |
| 100 | 0.150 s | 0.00308 | 0.00821 |
| 300 | 0.372 s | 0.000766 | 0.00335 |
| 1,000 | 1.228 s | 0.000142 | 0.000923 |

At 1,000 updates the worst P2-hand gain relative to B among these roots was **-0.00844**: a small aggregate duality gap does not ensure every hand meets its guard. For three selected roots, 10,000 updates took about 12.8 seconds each. Their duality gaps were 0.0000143, 0.000000290, and 0.00000125, and all three then had nonnegative measured per-hand gains. This is a convergence check, not a proof that 10,000 updates will suffice everywhere.

The saved LP root audit has 1,842 rows, a median **0.216 seconds per root**, and a sum of **2,140 seconds** over all its recorded solves. Four selected difficult roots took **37–94 seconds each** with LP; CFR+ took about **1.23 seconds each** at 1,000 updates. Conversely, easy late roots took the LP only **0.05–0.20 seconds**, so this unbatched CFR+ implementation is slower there. The LP's previously reported 1,068 seconds counted only the last resumed evaluator process; it did not include cached rows solved by earlier processes. These figures are wall-clock measurements on the same 5090, not a controlled end-to-end benchmark with equal accuracy targets.

## GPU use and policy quality

The implementation vectorizes all **126 × 126 hand pairs within a root** on CUDA. It processes roots **one at a time** and launches multiple small GPU operations for every sequential CFR+ update. Thus these timings establish a working GPU baseline; they do **not** establish efficient utilization of the 5090. Grouping roots with the same final claim into a batch is the next throughput test. The grouped implementation must reproduce the single-root strategy and exact audit before its speed is trusted. Kernel fusion or CUDA graphs may help after that, but have not been measured.

The gadget and the guarded LP solve different objectives. The LP maximizes the entered P1 value subject to a separate per-P2-hand guard. A standard root gadget lets P2 opt out, so an equilibrium can be nearly indifferent to the policy in the entered branch. For the history `(8,13,24,29)`, 10,000-update CFR+ had duality gap **2.9e-7**, yet P2 entered with probability only **3.4e-6** and the returned P1 row's entered value was **0.07585 below** the saved guarded LP row. That is not a convergence failure: the root gadget alone does not select the best safe entered policy. We should settle the desired objective or tie-breaking before evaluating a receding CFR+ policy in whole games.

## Reproducibility

- [CFR+ solver](../../../scripts/solve_cfr69_call_horizon_cfr.py), [12-root benchmark](../../../scripts/benchmark_cfr69_call_horizon_cfr.py), and [small-game correctness test](../../../tests/test_cfr69_call_horizon_cfr.py).
- [12-root result](../../../artifacts/cfr69_call_cfr_benchmark_20261023/roots12/results.json) and [10,000-update check](../../../artifacts/cfr69_call_cfr_benchmark_20261023/hard3/results.json) are stored on the laptop. The 5090 was instance `55757575`; the earlier LP processes were paused throughout this benchmark.
