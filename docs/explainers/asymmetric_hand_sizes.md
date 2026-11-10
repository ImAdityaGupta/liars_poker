# Asymmetric hand sizes

Implemented on 27 October 2026. This adds ordered, publicly known hand sizes to
the game and neural training paths. It does not introduce random seating or a
network trained across multiple game specifications.

## Defining the game

```python
from liars_poker import GameSpec

spec = GameSpec(
    ranks=4,
    suits=4,
    hand_size=1,
    hand_size_p2=3,
    claim_kinds=("RankHigh", "Pair", "TwoPair", "Trips"),
    suit_symmetry=True,
    allow_exact=False,
)
```

P1 always opens. Here P1 receives one card and P2 receives three. Swapping the
sizes produces a different game, not merely a relabelling of networks.

One training run learns both players' strategies for this allocation. To learn
both allocations, run `(1, 3)` and `(3, 1)` separately. A policy trained for one
allocation must not be rebound or resumed as the other, even though its network
dimensions match.

The original `hand_size=2` still means `(2, 2)`. An explicit
`hand_size_p2=2` is normalized to the same spec. Sizes must be positive integers
and the deck must contain enough cards for both hands. Zero-card hands are not
supported.

The public accessors are:

| Accessor | Value in this example |
| --- | --- |
| `spec.hand_sizes` | `(1, 3)` |
| `spec.hand_size_for(0)` | `1` |
| `spec.hand_size_for(1)` | `3` |
| `spec.total_cards` | `4` |
| `spec.asymmetric_hands` | `True` |

Use these in new game-dependent code rather than treating `spec.hand_size` as
the size of whichever player's hand is currently being processed.

## What remains unchanged

- Claim IDs, history bits, and Call/Exact action encodings are unchanged.
- The claim catalogue depends on ranks and enabled claim families. Changing
  hand sizes does not add an action column. Claim possibility checks use the
  combined number of cards.
- An information set still contains the seat, its own hand, and public history.
- Standard neural inputs remain own-hand rank counts plus history bits. They
  do not allocate one input slot per card.
- Regret and strategy networks remain separate for each seat. The Q baseline
  receives P1 counts, P2 counts, and history in that fixed order.
- Regret target construction, clipping, record weighting and O4 objectives do
  not need different mathematical definitions for unequal hands.

The `(1, 3)` and `(3, 1)` examples retain the original 18-claim game's four-card
total and 22 ordinary neural inputs. Setting `allow_exact=True` independently
adds the Exact action, just as for symmetric hands.

## Supported paths

| Component | Asymmetric support |
| --- | --- |
| `Env.reset`, `reset_fast`, Call and Exact resolution | Yes; explicit deals validate sizes and card availability. |
| Standard neural, random, dictionary-tabular and commit-once policies | Yes; commit-once materialization enumerates the acting seat's hands. |
| Neural CFR+ recursive traversal | Yes. |
| Neural CFR+ `gpu_native` traversal on CPU/CUDA | Yes; full/sampled own expansion, Q baselines and ordinary replay retain their existing options. |
| Deep CFR recursive, batched and GPU-native dealing/training | Yes. |
| Neural BR and neural FSP tensor deal sampling | Updated to the ordered allocation. Their unrelated existing restrictions still apply. |
| Posterior Call and Exact averaging | Yes, in the existing nonstreamed rank-multiset traversal path. |
| Neural average/current policy export, O4 and checkpoint resume | Yes. |
| Dictionary `best_response_exact` | Yes; an exhaustive small-game reference, not a scalable evaluator. |
| `LimitedBestResponse` against neural policies | Yes, including Exact; hand enumeration and beliefs are seat-aware. |
| Dense policies, dense CFR/FSP, dense compilation and compact regret-table forks | No; unequal specs are rejected. |
| Batched limited BR and sampled whole-game evaluation | Yes, including Exact; queries, terminal values, sampling and confidence intervals are seat-aware. |
| Streaming exact BR | Not ported; unequal specs are rejected. |
| Optional claim-probability input features | Not ported; unequal specs are rejected. |
| Spec-aware D8M-derived launcher | Yes, with an explicit JSON configuration; CPU end-to-end checks are included. |
| Nested/hybrid experiment scripts and other hard-coded launchers | Not advertised as asymmetric-compatible. |

The restrictions that already applied still apply. For example, posterior
terminal averaging requires suit symmetry and cannot be combined with streamed
traversal. Enabling asymmetric hands does not bypass those checks.

CUDA aggregate-then-clip now checks the supported backend/device rather than
requiring equality with one of three hard-coded symmetric specs. Its grouping
is over encoded information sets within each player's buffer; it has no
equal-hand-size requirement.

## Small neural training example

This is a **smoke configuration**, not a strength benchmark or a reproduction
of the best historical 18-claim run.

```python
import torch

from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.serialization import save_policy

trainer = DeepCFRPlusTrainer(
    spec,
    device="cuda" if torch.cuda.is_available() else "cpu",
    regret_hidden_sizes=(64, 64),
    strategy_hidden_sizes=(32, 32),
    regret_buffer_capacity=100_000,
    strategy_buffer_capacity=100_000,
    validation_buffer_capacity=128,
    validation_fraction=0,
    regret_train_steps=2,
    strategy_train_steps=2,
    batch_size=128,
    regret_batch_size=128,
    traversal_backend="gpu_native",
    traversal_batch_size=4,
    device_replay=True,
    strategy_replay_device="cpu",
    regret_target_mode="aggregate_then_clip",
    regret_accumulation_mode="cumulative",
    regret_increment_reach_mode="none",
    regret_record_weighting="unit",
    regret_positive_weight=0,
    call_averaging=True,
)

for _ in range(5):
    metrics = trainer.run_iteration(traversals_per_player=(4, 8))

save_policy(trainer.average_policy(), "artifacts/asymmetric_smoke/average_policy")
save_policy(trainer.current_policy(), "artifacts/asymmetric_smoke/current_policy")
trainer.save_checkpoint("artifacts/asymmetric_smoke/latest.pt")
```

`training.neural_runs.run_neural_cfr_plus` provides the usual timed/iteration
loop, logs and checkpoint resume. It compares the complete ordered spec before
resuming. The `cfr_plus_30` and `cfr_plus_69` trainer factories also now honor a
serialized `config["spec"]`; their defaults remain unchanged. This does not
make their historical experiment launchers generic: use the library entry
points when supplying a new game.

For a real run, choose capacities and roots deliberately. Separate roots and
traversal microbatches per seat already work; do not assume the old symmetric
P1:P2 work ratio remains appropriate. The game support is tested, not the
optimal learning rate, expansion schedule, network capacity or root allocation.

## Hand enumeration and posterior averaging

```python
from liars_poker.core import possible_starting_hands

p1_hands = possible_starting_hands(spec, pid=0)
p2_hands = possible_starting_hands(spec, pid=1)
```

Omitting the seat continues to work for symmetric games. It raises for an
asymmetric game, catching old callers that would otherwise give both players
P1's hand domain.

With different sizes, a truth table is rectangular: P1 hands by P2 hands. The
reverse truth table is its transpose. **Conditional probabilities are not
generally transposes:** P2's hand distribution given P1's hand must account for
the available cards and multiplicities, and vice versa. Unique rank-multiset
hands are not equiprobable.

Traversal maintains separate hand lookups and conditional priors for each
seat. Opponent action queries evaluate that opponent's own hand domain; the
likelihood cache includes the actor. Observed actions update the appropriate
posterior before a terminal payoff is averaged. The symmetric path retains its
shared hand tensors rather than duplicating their storage.

## Evaluation and interpretation

For tiny games, use `algo.br_exact.best_response_exact(spec, policy)`. Its
returned computer's `exploitability()` supplies the two best-response win
probabilities. The generic saved-policy exact evaluator uses this reference
backend for asymmetric games instead of compiling a dense policy. This remains
exponential in the public game tree: **do not queue it blindly on an 18-, 30-
or 69-claim asymmetric run**.

`algo.br_limited_dense.LimitedBestResponse` can query a neural policy directly,
despite the historical filename. It supports unequal hand domains. Its
`evaluate_seat` method evaluates its resulting responder by enumerating the
remaining game; limited search depth does not make that evaluation cheap for
arbitrarily large games. The high-throughput batched/sharded experiment
evaluators have not been ported here.

Unequal cards can change the equilibrium's first-seat win probability. A
policy's distance from a 50% self-play win rate is not its exploitability.
The existing zero-sum exploitability convention remains:

```text
BR win probability as P1 + BR win probability as P2 - 1
```

Both best responses must be computed for the **same ordered spec**. Limited
responders supply discovered exploitability, not an exact certificate. Record
the two seat values as well as their sum. `eval_both_seats` exchanges which
policy controls each seat; it does not change the spec's hand allocation.

## Storage and backwards compatibility

Symmetric JSON, short names, environment hashes and policy format versions are
unchanged, including the optional Exact flag. Asymmetric specs serialize
`hand_size_p2`, use ordered names such as `h1-3`, and save policies with format
version 3. Older policy readers reject that version rather than silently
ignoring the allocation. New code reads legacy five-/six-field pickled specs
and the new seven-field form.

Neural checkpoints retain the complete spec and both players' buffers. O4
frozen inputs carry the same spec through refitting and publication. Unequal
checkpoints require this implementation; equal tensor dimensions are not
permission to resume a different game. Existing symmetric policies are not
automatically converted into strategies for new allocations.

## Verification

Tests are in `tests/test_asymmetric_hands.py`,
`tests/test_asymmetric_neural.py`, and `tests/test_asymmetric_evaluation.py`.
They cover physical-deal probabilities, both seat orders, independent exact
best responses, posterior-conditioned raw regret targets, Call/Exact payoffs,
18-claim training, Q-assisted sparse traversal, O4, serialization and resume.
Symmetric/Exact regression tests are also retained.

CUDA-specific tests are included and skip when CUDA hardware is unavailable.
The implementation was tested locally on CPU, including the tensorized GPU
traversal code running on CPU; an actual CUDA hardware smoke test is still
required before a long asymmetric GPU experiment.

The final focused run passed **257 tests and 49 subtests**, with five CUDA
tests skipped. This includes the new tests and regressions for Exact, the 18e
recipe, posterior averaging, Q baselines, suffix repetition, opponent expansion,
O4, reservoirs and existing exact/limited solvers. `git diff --check` passed.

A broader `tests/` run stopped at five unrelated failures in historical
dashboard assertions and fixtures: `test_cfr69_allocation_calibration.py`,
`test_cfr69_expansion_fit_screen.py`, and `test_cfr_plus_69_lr_screen.py`. These
expect older dashboard fields or omit configuration/fixture attributes already
required before this change; they were not modified as part of this work.

## Integrated neural experiment pipeline

Updated 27 October 2026. The launcher, O4 publication, sampled evaluator and
read-only monitor are connected. Hardware validation is still outstanding;
this is not evidence of a successful long asymmetric training run.

### 1. Launcher and recipe

`scripts/run_cfr_plus_69_sparse_adaptive.py --config FILE` now accepts an ordered
spec and explicit overrides. Recipe construction and validation live in
`liars_poker/training/cfr_plus_69.py`; the historical no-config CLI is unchanged.
The runner derives Q input/output sizes from the actual rules, including Exact,
and uses the configured CPU/CUDA device for training, Q and O4. Resume checks
the ordered spec, not just network dimensions.

`"recipe": "d8m"` selects **unit regret weights**, cumulative aggregate-then-clip,
full/8/8 own expansion, recursive Q, linear strategy weighting, 120 regret and
30 online strategy steps, and the existing O4 fit. The first action-schedule
entry is bypassed by full-first: `[1, 8, 8]` means full/8/8/8/... claims, with
terminal actions separate. Inclusion corrections and strategy weights remain.
See [the historical D8M recipe](69_claim_neural_cfr_plus_recipe_and_lessons.md).

Unequal specs must specify `root_weights`, for example `[1, 1]`. These split
the total root budget, **not** the edge budget. Equal roots need not give equal
work. Per-seat record-capacity limits can reduce either count. The existing edge
controller changes the total root budget, and the optional CUDA microbatch
controller adjusts batching separately for each seat. No historical 1:4 ratio
is silently applied. Logs include actual roots, edges, rows, traversal/fitting
seconds and CUDA traversal memory samples by seat. Regret-buffer overwrites fail
explicitly rather than discarding generated data.

An optional `edge_schedule` lists increasing `{iteration, edge_target}` pairs.
The target changes at the start of that numbered iteration's continuation;
the total root controller approaches it rather than guaranteeing an exact edge
count. By default Q fits every `max(1, round(100M / target))` iterations, adjusting
when a scheduled target changes. An explicit `q_fit_iterations` overrides that
rule. The checkpoints retain Q replay/fitter, trainer state, RNG, edge and
microbatch controllers. Atomic rolling saves and pending-snapshot recovery are
retained; zstd needs its executable installed. An OOM still requires resuming
the last good checkpoint, not continuing a partially completed iteration.

Two checked-in examples:

- `configs/neural_cfr_plus/asymmetric_18e_cpu_smoke.json`: tiny networks and
  budgets for laptop plumbing checks, **not** a strength experiment.
- `configs/neural_cfr_plus/asymmetric_69_d8m_reference.json`: a GPU reference
  with an **untuned example** 200k→1M→2M→8M edge ramp. Neither its stage boundaries,
  equal root split nor applying 120 fitting steps from the beginning has been
  validated as optimal. Calibrate on hardware before a long run.

From the repository root, with the virtual environment active:

```powershell
python scripts/run_cfr_plus_69_sparse_adaptive.py --config configs/neural_cfr_plus/asymmetric_18e_cpu_smoke.json --run-dir artifacts/asymmetric_18e_smoke --max-iterations 2
```

Repeat the same command with a larger absolute `--max-iterations` to resume.
Use a new directory for a different ordered allocation or recipe. A `PAUSE`
file in the run directory requests a graceful checkpointed stop. O4 runs at
snapshot boundaries and pauses training; evaluation does not.

### 2. Sampled evaluation and monitoring

`BatchedLimitedBestResponse` now supports separate hand domains and Exact.
`liars_poker/eval/sampled_best_response.py` samples complete trajectories while
integrating out the opponent hand using exact blockers and history likelihoods.
Own hands are sampled from each seat's physical-deal marginal. D1 action choices
batch network queries across histories/trajectories. At each real decision the
responder replans; **CALL is the planning leaf**, not a rule that actual games
must stop after one decision. Opponent Exact and responder Exact are included
when enabled. No exhaustive whole-game evaluation is called by this pipeline.

Run evaluation in a separate process, then optionally start the monitor:

```powershell
python -m liars_poker.eval.neural_snapshot_queue --run-dir artifacts/asymmetric_18e_smoke --games 200 --block-games 50 --workers 2
python -m liars_poker.eval.neural_run_monitor --run-dir artifacts/asymmetric_18e_smoke --port 18804
```

The monitor is at `http://127.0.0.1:18804`, read-only and loopback-bound. It shows
training/spec state, per-seat telemetry, evaluator queue, seat values and a
log-y discovered-gap graph with confidence intervals. It polls without a page
reload. Use `--evaluation-dir` if the evaluator output is stored separately.

Add `--watch` to the evaluator during training. It prioritizes the latest
snapshot below `--games` per seat, then increases precision on the least-sampled
snapshots. It switches jobs between blocks, never interrupts training, and only
loads published `READY.json`/`average_policy` snapshots—not trainer checkpoints.
CPU workers shard reproducible game IDs; GPU inference uses one process. Actual
GPU/large-game throughput has not been measured in this integration work.

Each output has frozen policy hashes, ordered spec, seed, search depth and method
identity. Atomic score shards prevent duplicate samples on resume. Changing
that identity requires another output directory. An output-directory `PAUSE`
file stops evaluation after its current block. A worker lock prevents two queues
writing together; after a hard process kill, verify it has stopped before
removing its stale `worker.lock`.

The score is `P(BR wins as P1) + P(BR wins as P2) - 1`, not either seat's distance
from 50%. Independent seat streams give the sum of seat-mean sampling variances;
the reported 95% intervals use a Student-t multiplier. They describe Monte Carlo
uncertainty only—not approximation error of D1. Tiny negative estimated gaps
are retained rather than clamped. Each allocation remains a separate game.

Tests cover all small-game batched action values, both orientations, Call/Exact,
neural/positive-regret policies, deeper and dense regressions, shard/batch
invariance, agreement with exhaustive evaluation, real CPU launcher/O4/resume,
parallel evaluator restart and rejection of mixed specs/evaluation identities.
The standalone original CPU test result above predates these integration tests.

Integration validation covered **296 passing tests and 49 subtests across the
regression and targeted reruns**, with five CUDA-only checks skipped. A resume
test initially rejected a manifest after the implementation changed during its
subprocess run; rerunning the complete five-test pipeline against the stable
code passed. An additional active-Q checkpoint test verifies matching next-step
losses and regret-network parameters after resume. A standalone two-iteration
18e `(1, 3)` smoke also published O4 and completed an eight-game-per-seat,
two-worker D1 evaluation. That tiny sample tests the pipeline, not strength.

Before a long GPU experiment, run the CUDA tests and a short six-rank smoke in
both orientations. Measure memory/throughput and tune seat allocation there.
Stronger optimized-opening diagnostics are a separate follow-up.

### 3. Continuation-table and hybrid improvement: a separate follow-up

The M/R/mu/rho launchers, continuation storage, local CFR solvers and hybrid
prefix/suffix adapters are not covered by the asymmetric support claim. Before
using them, generalize hand-pair indexing, chance weights, truth/payoff tables,
reach tensors, responder menus and policy lookup to the two hand domains.
Continuation caches must include the ordered spec and frozen policy identities;
matching network dimensions do not make columns interchangeable across games.
Test leaf values and local solves against tiny asymmetric references, then
benchmark the real storage/inference path. This work is not needed to train
the initial D8M-like neural blueprint.

### 4. Unsupported paths that need not block the baseline

- Dense policies/CFR/FSP, dense compilation and compact ramp8m regret tables
  remain symmetric-only. Porting them does not solve their full-history memory
  growth at 39 or 69 claims.
- Streaming exact best response remains unported. Large-game exact evaluation
  is not a prerequisite for the neural run.
- Optional claim-probability features remain unsupported for unequal hands;
  standard rank-count/history inputs are supported and sufficient to reproduce
  the D8M architecture.
- A single network trained across several allocations is not implemented.
  Train `(x, y)` and `(y, x)` separately for now; each run learns both seats.

**Readiness criterion:** hardware-validated neural training plus a checked,
efficient sampled evaluator and a resumable monitored launcher. The existing
CPU test results establish useful correctness coverage, but do not establish
CUDA throughput, long-run learning quality or the optimal asymmetric recipe.
