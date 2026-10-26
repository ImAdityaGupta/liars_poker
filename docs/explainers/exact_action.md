# Exact: an optional terminal action

## What it means

Set `GameSpec(..., allow_exact=True)` to enable **Exact** alongside **Call**.
The default is `False`.

- **Call:** the actor wins if the previous claim is false.
- **Exact:** the actor wins if the previous claim is true **and no higher
  configured claim is true** over the two players' combined hands.
- Otherwise the actor loses. The stakes are the usual single-game win/loss.
- Neither terminal action is legal before a claim. Both end the game immediately.

“Exact” does not mean an exact count of cards. If the only configured families
are high cards and pairs, three threes can make Pair:3 exact. Enable Trips and
that same declaration loses. Claim order comes from the configured rules, not
a separate poker ranking.

Truth is not monotone in claim order. With two ones and two threes, Pair:1 is
true, Pair:2 is false, and Pair:3 is true. Checking only the next claim would
incorrectly declare Pair:1 exact; the implementation considers all higher claims.

```python
from liars_poker import EXACT, Env, GameSpec

spec = GameSpec(
    ranks=3, suits=2, hand_size=1,
    claim_kinds=("RankHigh", "Pair"),
    suit_symmetry=True, allow_exact=True,
)
env = Env(spec)
env.reset(hands=((3,), (3,)))
env.step(env.parse_action("Pair:3"))
result = env.step(EXACT)
assert result["winner"] == "P2"
```

## Encoding and compatibility

The implementation adds a terminal action, **not a claim**.

| Item | Ordinary game | Exact-enabled game |
|---|---|---|
| Call ID / output column | `-1` / `0` | unchanged |
| Claim i ID / output column | `i` / `i + 1` | unchanged |
| No-claim sentinel | `-2` | unchanged |
| Exact ID / output column | unavailable | `-3` / `number_of_claims + 1` |
| Live history bits | one per claim | unchanged |
| Neural infoset inputs | hand counts and history features | unchanged |
| Action outputs | claims + Call | claims + Call + Exact |

Use `Rules.action_column()`, `Rules.column_action()`, `Rules.action_count`,
`Rules.terminal_actions`, and `is_terminal_action()` instead of assuming every
non-Call action is a raise. `Rules.claim_columns` gives the claim-only slice.

The neural traversals always evaluate both legal terminal actions directly.
Neither consumes the sampled **claim** expansion budget. Opponent actions are
sampled from the policy including both terminals. GPU-style traversal computes
the highest true claim once per dealt hand pair and reuses it throughout that
batch; it does not rescan all claims at every node.

### Existing games and artifacts

- With Exact disabled, canonical spec JSON, environment hashes, short names,
  feature layouts, and policy output shapes remain unchanged.
- Old spec dictionaries without the flag load with `allow_exact=False`.
  Old five-field pickled `GameSpec` objects also load with the flag disabled.
- Exact-enabled games have a different environment hash and an `_exact`
  short-name suffix.
- Ordinary policy saves still use serialization format 1. Exact-enabled saves
  use format 2, so older code rejects them rather than silently ignoring the rule.
- Fixed-spec dense/neural policies reject binding to a different spec.
  Existing ordinary-game networks are **not** automatically converted or padded.
  Train a new Exact policy instead.
- Action-conditioned policies add an `is_exact` action feature only for the
  enabled variant. Their ordinary-game feature layout is unchanged.

The legacy dense-CFR checkpoint format preserves regrets and average accumulators,
but reconstructs the current strategy when loading. It was already not a promise
of bit-for-bit equivalence to uninterrupted alternating updates. This change
does not redesign that format. Neural CFR+ checkpoints preserve the new rule flag,
networks, replay, and the existing resume machinery.

## Supported paths

| Area | Exact support |
|---|---|
| `core.py`, `env.py`, `infoset.py` | Legality, parsing/rendering, both step methods, terminal resolution |
| Random, sparse/dense tabular, mixtures | Play and serialization |
| Neural average, regret-matching and Q policies | Action masks, output mapping, play and serialization |
| Action-conditioned policies | Separate terminal features, play and serialization |
| `algo/br_exact.py` | Dictionary exact best response |
| `algo/br_exact_dense_to_dense.py` | Dense exact best response and fixed-policy evaluation |
| `algo/br_exact_dense_new.py` | Iterative exact BR, within its existing claim-family support |
| `algo/br_exact_streaming.py` | Streaming BR and checkpointed frontier runner |
| `algo/br_limited_dense.py` | Reference depth-limited search; continuation leaves still deliberately Call |
| Dense CFR / CFR+ / external-sampling CFR | Terminal updates and policy averages |
| Deep CFR | Recursive, batched, and tensorized traversal |
| Neural CFR+ | Recursive and tensorized traversal; sampled claims, opponent splitting, streaming, suffix repeats; posterior terminal averaging in nonstreamed tensor traversal |
| Dense-CFR training save/load and PSRO metadata | Preserve the spec flag |

The Exact-specific tensor tests run the GPU-style implementation **on CPU**.
A real-CUDA performance/memory smoke test remains necessary before a large
Exact-enabled GPU experiment. Existing CUDA aggregation restrictions still
apply to the same validated 18-, 30-, and 69-claim layouts, now also permitting
their Exact-enabled variants.

### Explicitly unsupported combinations

These paths raise `NotImplementedError` for Exact instead of evaluating the
wrong game:

- Optimized `BatchedLimitedBestResponse` and its dependent evaluators.
  Use the reference `LimitedBestResponse` or an exact solver.
- Neural best-response training based on `NeuralBRTrainer`, including its
  PPO/fitted-return subclasses; GPU FSP collection.
- Dense subgame re-solving and frozen-prefix/hybrid traversal paths.

Historical experiment scripts, old algorithms, and graphical interfaces are
not all generalized by this change. In particular, do not reuse a script that
treats every positive action column as a claim. The supported core API is the
starting point; adding a GUI button or adapting an old experiment is separate work.

The combined 18-claim runner is now adapted: see
[the 18e recipe and commands](18e_combined_neural_recipe.md). Its posterior
averaging handles both Call and Exact, including conditioning on an opponent's
observed terminal action. The default ordinary-game recipe is unchanged.

## Tests and files to review

- `tests/test_exact_action.py`: game identity, legal actions, actual wins/losses,
  all claim families, nonmonotone truth, disabled-rule rejection, policy and
  mixture persistence, unchanged ordinary-game encodings.
- `tests/test_exact_action_solvers.py`: exhaustive physical deals in both
  symmetry modes; agreement between dictionary/dense/iterative/streaming BRs;
  realized BR win rates in both seats; small-game CFR convergence; terminal
  regret targets checked against an independently enumerated game tree;
  learned-baseline overrides, claim budgets, and checkpoint continuation.
- `tests/test_br_exact_streaming.py`: the partitioned worker/finalizer workflow
  now runs for both rule variants.
- Existing traversal, Q-priority, call-averaging, recipe, reservoir, and limited
  search tests protect the ordinary game.

Validation on 26 October 2026, including the 18e recipe extension: **188 tests
and 49 subtests passed** across the Exact tests and selected existing regression
suites. One CUDA smoke test was skipped because no CUDA device is available.
`git diff --check` also passed. Four warnings concern the existing dense-checkpoint
use of `datetime.utcnow()`, not Exact. No VM test was run.

Run from this worktree with a Python environment containing pytest:

```powershell
python -m pytest tests/test_exact_action.py tests/test_exact_action_solvers.py tests/test_br_exact_streaming.py
```

For this review, pytest was installed into the ignored worktree-local
`artifacts/test_dependencies` directory rather than changing the shared venv.
Set `$env:PYTHONPATH = (Resolve-Path artifacts/test_dependencies).Path` to use
that copy with the main checkout's `.venv/Scripts/python.exe`.

This work was developed on branch `feature/exact-action`, in
`artifacts/worktrees/exact-action`, to avoid interfering with agents working in
the main checkout. The implementation was committed as `90c04ea` and
fast-forwarded into `main` on 26 October 2026, preserving unrelated local work.
No VM code, checkpoints, or policies were modified.
