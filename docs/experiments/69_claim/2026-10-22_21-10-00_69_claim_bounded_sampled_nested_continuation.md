# Bounded sampled continuation for repeated local resolving

## Question

Can we evaluate a candidate P1 action using a *complete* policy that resolves again at subsequent P1 decisions, without recursively solving every branch of the 69-claim game?

The [exact-terminal smoke](2026-10-22_20-55-00_69_claim_nested_terminal_smoke.md) expanded all successor branches and grew rapidly as it moved earlier. This experiment instead simulates a fixed number of complete games. At each later public history actually reached by those games, it computes one local CFR+ policy and applies that policy to all trajectories at the history. Unvisited branches do no work. Calls have exact terminal payoffs.

## Prototype

The code is [benchmark_cfr69_sampled_nested.py](../../../scripts/benchmark_cfr69_sampled_nested.py), with [small exact checks](../../../tests/test_cfr69_sampled_nested.py). The chosen root is P1's third decision after public claims `(10, 11, 26, 31)`. M08's first two P1 tables supply the root's counterfactual private-hand reach; `0.06243` is **not** a whole-game visit probability, because P2's earlier action reach is excluded.

For this timing pilot, the frozen continuation policy uses a local 20-update CFR+ solve whenever P1 next acts. Its leaf approximation is an exact dynamic-programming backup of a simple *uniform* P1 policy against four fixed P2 options: call, raise by one, raise by two, and raise to claim 68. The sampled game then uses the local resolved rows at each visited later P1 decision and continues to the real terminal result. B is loaded to obtain the game spec and hand truth; no B action is selected in a continuation. A transient per-batch cache lets trajectories that share a public history reuse one local solve. Child P1 reach multiplies **all** P1 hand rows by the probability of the observed P1 action.

This is a cost and wiring prototype. The four P2 options are weak, the uniform backup is a crude approximation, and the cached local solver may therefore favor an unrealistic line. The guarded option compares against that same approximate uniform reference, **not** the value of the actual complete resolved policy. Its root-gadget entry statistic cannot establish safety for the full sampled policy.

## 5090 measurements

All rows below used the same root and a single 5090 GPU. Times exclude Python startup and loading the game/M08 snapshots. A sampled row is one complete trajectory for a sampled private-hand pair, candidate P1 claim, and P2 option. A P1 visit can be a forced final call. The sampled action values printed in the JSON are unweighted diagnostic means, **not** whole-game win rates or solver-ready counterfactual values.

| Candidate raises | P2 hands per supported P1 hand × repeats | Guard | Sampled rows | Later P1 visits | Distinct later CFR+ solves | Rollout passes | Inner wall time |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 32, 45, 60 | 2 × 2 | No | 4,320 | 3,254 | 8 | 2 | 1.28 s |
| 32, 45, 60 | 2 × 2 | Yes | 4,320 | 3,285 | 19 | 3 | 2.00 s |
| 32, 45, 60 | 8 × 4 | Yes | 34,560 | 26,383 | 32 | 3 | 3.25 s |
| **All 37 legal raises** | **2 × 2** | **Yes** | **53,280** | **39,769** | **294** | **3** | **15.83 s** |

For the full-action row, building local leaf values took 8.65 s and local CFR+ took 7.01 s. It used 180 sampled hand pairs (90 supported P1 hands × two sampled P2 hands), two repeats, 37 candidate raises, and four P2 options. The remote command took roughly 25 s including startup and data loading. The earlier tail control at last claim 62 finished 720 sampled rows and five later solves in 0.54 s.

The guarded full-action run reported mean virtual P2 entry of `0.00165`. That is a property of this **approximate uniform-reference gadget**, not evidence that the actual recursive continuation is safe or that the solver found an improvement. The JSON's standard errors are also naive trajectory standard errors: they do not account for shared private-hand pairs or stratified sampling.

The longer continuation control `(10, 11, 12, 13)` with candidate raises 14 and 18 took 2.36 s for 2,496 sampled rows and 52 later solves, across three passes. Its M08 P1 counterfactual reach was only `2.21e-5`, so it is a depth stress check, not a representative root.

Durable measurements are in [artifacts/cfr69_sampled_nested_20261022](../../../artifacts/cfr69_sampled_nested_20261022). The 5090 instance `55757575` remains running, as requested.

The full-action command, from the repository root, was:

```bash
/venv/main/bin/python scripts/benchmark_cfr69_sampled_nested.py \
  --history 10 11 26 31 --all-legal-claims \
  --p2-hands-per-p1 2 --reps 2 --iterations 20 --device cuda --guarded \
  --output artifacts/cfr69_sampled_nested_20261022/full_action_root_guarded_gpu.json
```

## What this establishes, and what it does not

Sampling complete trajectories prevents the exponential branch expansion of naive recursive continuation. In this restricted pilot, tens of thousands of trajectories needed hundreds of local solves and seconds, rather than millions of exhaustive recursive solves. The number of unique later histories, strength of the P2 continuation menu, and required Monte Carlo accuracy will determine the real cost. The current fixed P2 options produce very short games, so these timings are optimistic for stronger responders.

The experiment **has not solved the candidate root or improved a playable policy**. A CFR+ root solve needs values indexed by P1 action, P1 hand, P2 hand or a correctly sampled equivalent, and P2 continuation choice. The printed means pool hands equally and cannot be fed into that solve. Also, a real handoff must update the complete reference policy's P1 range after its hand-dependent candidate action, represent the P2 range after observed raises, and obtain opt-out values from that same complete reference policy. This prototype uses a hand-independent provisional root action and does not perform those later posterior updates. Paired rollout estimates and conservative error margins are needed before treating a sampled root gadget as a safety guarantee.

## Next experiment

Freeze one complete reference policy version. At one commonly reached third-decision root, sample **solver-compatible** continuation values under that frozen version, using common random numbers for the candidate and opt-out values. Keep exact calls, put B/J/Call and a saved responder into the P2 menu, and solve only that one root. Evaluate the modified whole-game policy against its own fresh depth-one responder and fixed B/J. Then freeze the modified policy as the next reference and repeat. This is a policy-iteration loop: each pass samples a *frozen* prior policy, so evaluating a leaf never recursively asks for its own new solution.
