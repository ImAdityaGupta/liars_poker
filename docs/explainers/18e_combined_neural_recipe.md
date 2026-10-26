# Running the best 18-claim neural recipe with Exact

## What changes

**18e** is the usual 18-claim game with `allow_exact=True`. It still has 18
claims, but **20 action outputs**: Call, 18 claims, Exact. Ordinary 18 claims
has 19 outputs. Histories and neural inputs are unchanged.

The implementation, integrated into `main`, supports the recipe from
[the combined 18-claim experiment](../experiments/18_claim/2026-10-05_18-00-00_18_claim_combined_neural_recipe.md).
Its ordinary-game O_inverse_P policy achieved exact exploitability **0.000826**
at iteration 16,500. That is a result for the old game, **not a prediction or
result for 18e**. The new terminal action can change equilibrium play, the game
value, traversal sizes and the best root allocation.

Start from scratch. Ordinary-game weights, resumable checkpoints and evaluation
scores are not interchangeable with 18e artifacts.

## Recipe retained

| Component | Setting |
|---|---|
| Game | 4 ranks, 4 suits, 2 cards/player; RankHigh, Pair, TwoPair, Trips; suit symmetry; Exact enabled |
| Seed | 17 |
| Regret / strategy networks | `(512, 512)` / `(256, 256)` |
| Regret update | Cumulative conditional, aggregate then clip, plain MSE; no division by iteration or reach adjustment |
| Own expansion / opponent sampling | All legal claims and both legal terminals / one policy-sampled action |
| Terminal variance reduction | Exact posterior expectation over opponent hands for both Call and Exact |
| Regret fitting | 24 steps/player/iteration, batch 1,024; Adam state retained |
| Regret learning rate | `max(1e-4, 1e-3 * min(1, 1000/t))`, with `t` the upcoming iteration |
| Online average fitting | 6 steps/player/iteration, batch 1,024, LR `1e-3`, linear strategy weights |
| Buffers | 1M regret rows/player; 8M CPU-resident strategy reservoir rows/player |
| Roots | K ramps linearly from 512 to 16,384 over 20k iterations; P1 about `0.6K`, P2 `3K`, rounding as in the original runner |
| Traversal microbatch | 2,048, as selected for the historical combined run; hardware-smoke-test before a long GPU job |
| O4 | Every 500 iterations; frozen reservoir and online weights/Adam state; 5,000 steps/player, batch **16,384**, cosine LR `1e-3` to `1e-5` |
| Evaluation | Exact BR in both seats for current, online-average and O4-average policies |
| Resume | One rolling full checkpoint; policy-only snapshots retained |

The O4 batch above is the existing runner's default, not the online fit batch.
O4 fits a separate copy: it does not replace the trainer's online strategy
network or affect regret updates. O4 pauses training at snapshot boundaries;
exact evaluation can run independently on CPUs. Neither cost is counted in
the logged measured training minutes.

This deliberately retains the historical recipe, not later 69-claim changes
such as unit regret weights, learned Q baselines, capped claim expansion or
adaptive LR. Full own expansion gives unit own-path inclusion probabilities
in this recipe anyway.

## The missing implementation

Previously, neural CFR+ supported Exact but explicitly rejected its combination
with call averaging. That gap is now implemented in
`liars_poker/algo/neural_cfr_plus_gpu.py`:

- Call averages the event that the preceding claim is false.
- Exact averages the event that it is the **highest true configured claim**.
  Checking only its own truth, or the truth of the next claim, is insufficient.
- The prior excludes blocked cards. Each observed opponent action updates the
  hand posterior using that action's likelihood under every possible hand.
- An opponent's sampled Exact action updates the posterior **before** its
  terminal payoff is averaged, just as a sampled Call does. Neither terminal
  is propagated as a claim continuation.
- Both legal terminal actions are evaluated at every own decision. No extra
  history bit or claim-expansion budget is needed for Exact.

The `call_averaging` option now covers both terminals when Exact is enabled.
The historical full-horizon mode is used here. Optional opportunity-limited
averaging retains its previous scope (own terminal evaluations up to the limit);
it is not used by this recipe. Posterior averaging requires nonstreamed
`gpu_native` traversal; that tensorized backend can also run on CPU for tests.

## Commands

Run from the **repository root** using an environment with the project
dependencies. The retained `artifacts/worktrees/exact-action` worktree also
supports these commands. Nothing below has been launched as a long experiment.

Trainer only, including synchronous O4 snapshots:

```powershell
python scripts/run_cfr_plus_18_neural_recipe_ablations.py train --output-root artifacts/cfr_plus_18e_combined --arm O_inverse_P --allow-exact --regret-schedule inverse --traversal-batch-size 2048
```

Trainer, three separate CPU exact-evaluation workers and the combined monitor:

```powershell
python scripts/supervise_cfr_plus_18_combined_recipe.py --output-root artifacts/cfr_plus_18e_combined --shared-lock-root artifacts/cfr_plus_18e_combined --allow-exact --traversal-batch-size 2048
```

The monitor listens on loopback port **8778**. For 18e it does not import the
ordinary-game control. It plots total exact exploitability and each seat's
raw BR win probability: it must not subtract the ordinary game's value of
0.5373 from a different game. Use `PAUSE` in the output root to pause at an
iteration boundary; remove it and repeat the same command to resume.

The old shell launcher assumes an ordinary-game control; use the Python
supervisor command above for 18e. The trainer and supervisor reject output
directories/checkpoints marked as a different variant.

To evaluate a saved policy separately:

```powershell
python scripts/evaluate_cfr_plus_18_fit_snapshot.py artifacts/cfr_plus_18e_combined/O_inverse_P/policy_snapshots/00500/average_policy
```

## Validation and remaining limits

- Independently enumerated terminal payoffs and full tiny-game traversal
  targets check blockers, nonmonotone claim truth, both seats, and posterior
  conditioning on opponent bids, Call and Exact.
- Ordinary-game regressions protect the previous recipe and encodings.
- CPU smoke tests exercise the actual 18e architecture, CLI, online fits,
  O4 snapshot publishing, and checkpoint reload. Exact evaluation of all three
  policy types is checked end-to-end on a smaller game to keep tests cheap.
- No long 18e training result or real-CUDA memory/performance result is claimed.
  Before a GPU launch, run a short CUDA smoke with the chosen capacities and
  microbatch. The historical CUDA aggregation whitelist accepts this spec's
  Exact-enabled variant, and action widths are dynamic.

Tests: `tests/test_exact_call_averaging.py`, `tests/test_18e_combined_recipe.py`,
plus the existing Exact and traversal suites. General rule support and
remaining unsupported algorithms are listed in [Exact](exact_action.md).

Validation on 26 October 2026: **188 tests and 49 subtests passed** in the
selected regression suite; the real-CUDA smoke test was skipped (no device).
`git diff --check` passed. The supervisor's shared single-instance lock was
also made Windows-compatible and tested for duplicate rejection and release.
