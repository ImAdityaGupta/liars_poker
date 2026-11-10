# 18 claims: repeated depth-two neural block learning

## Question

Can repeated shallow searches and their own value targets improve a shared
public-belief value network, and thereby improve the complete policy?
The successful matched-oracle diagnostic supplied expensive terminal solutions.
Here every nonterminal search leaf uses the network, including late blocks.

Ordinary 18 claims, four ranks, four suits, two cards per player; no EXACT action.
This is a bounded implementation experiment, not a claim of ReBeL equivalence.

## Algorithm

1. Freeze one shared value network for a collection round. Initialize round 0
   from the existing rich-feature value model (`capacity_rich/model.pt`). That
   initialization was trained with terminal-solve supervision; this experiment
   generates no new terminal teachers.
2. At a public belief, expand two public actions. Evaluate calls exactly and
   query the network at nonterminal boundaries, using the current search
   iterate's beliefs. Run 256 alternating CFR+ updates.
3. Save the linearly weighted average of the post-update root hand values as
   the supervised target for both player heads. Sample a post-update iterate
   with probability proportional to its update number and retain its complete
   local block policy.
4. Sample a trajectory through that block. One randomly selected player may
   explore uniformly with probability 0.25 at its decisions. Update likelihood
   factors using the selected policy, then start another depth-two solve at a
   nonterminal block boundary. The deal-compatibility matrix converts these
   factors to posterior hand probabilities. An all-zero factor uses the logged
   uniform fallback convention.
5. Collect 16,384 starting trajectories. The identical initial-root search is
   computed once; its target retains its full visit weight. Batch later roots
   by last claim and acting seat. Store their beliefs and hand-value targets.
6. Refit the shared network for 2,000 Adam steps (batch 1,024, initial learning
   rate 0.00015, cosine decay to 20%, Huber loss). Retain four rounds of replay,
   splitting fit sampling equally between the new round and older replay.
   Inputs with the same canonical rounded PBS share a stable validation split;
   this is a PBS-group holdout, not an independent trajectory test.
7. Evaluate, retain the model, and repeat for six learning rounds. Exact
   exploitability does not choose whether to accept a training round. The
   supervised validation score selects the fit checkpoint, including step 0.

The shared model has two hand-value heads with rich belief and claim features.
There is no policy network. CFR+ clips cumulative regrets; this differs from
the signed linear-CFR solver used in the reference implementation. Our target
and sampled-policy conventions use full alternating post-update iterates.

## Evaluation and interpretation

For each round, construct 32 complete hidden-seed policies by repeatedly
retaining sampled blocks and resolving only at their boundaries. No terminal
average exception, extra exact tail, exploration, or action smoothing is used
in deployment. Combine policies using own-reach realization weights, and run
exact tabular best responses in the full 18-claim game.

The same seed population is used across rounds. These are exact scores for
that finite population, not an exact score for infinitely many random search
seeds. There is no sampled-game confidence interval. At the end, reconstruct
the best routine checkpoint with 128 seeds and independently verify its full
best-response score using CPU/FP64. The first 32 seeds are shared with routine
evaluation; this is a larger-population audit, not an independent holdout.

Gap is `100% - P1 win against BR - P2 win against BR`. Smaller is better.
A lower held-out value loss alone does not establish a better policy.

## Efficiency and checks

- CUDA-graph local search; batched network inference; root grouping by shape.
- Default search batch ceiling 2,048 and 300,000 public nodes per batch.
- One opening solve with sampled iterate reuse, instead of repeated identical
  solves for each starting trajectory.
- Tests cover correlated deals, belief updates, boundary probabilities,
  target averaging, hidden-seed mixtures and terminal-policy conventions.
- GPU smoke must exercise collection, fitting, repeated-block policy
  construction, checkpoint loading and an independent exact evaluator.

This does not enumerate every public history for training. Enumeration is
reserved for the small-game policy evaluation. Neither terminal teachers nor
complete policy materialization is required for the intended larger-game
training loop; exact full-game evaluation will cease to be practical there.

## Running and artifacts

Research VM 58333403, RTX 5090. The separate 5v5 trainer is unchanged.
Launch script: `scripts/start_pbs18_block_learning.sh`.
Driver: `scripts/run_pbs18_block_learning.py`.
Collection: `scripts/pbs18_block_learning.py`.

Remote outputs: `artifacts/pbs18_20261104/block_learning/`.
Log: `artifacts/pbs18_20261104/block_learning.log`.
Each round saves targets, model, policy, scores and timing. `status.json` and
`events.jsonl` describe progress. Completed rounds and saved targets resume
without recollection. The existing PBS owner lock serializes this work.

Status: launched 4 November, approximately 00:48 UTC, tmux
`pbs18_block_learning`. Ten tests passed on the VM. A complete one-round
smoke (512 trajectories, eight search updates) passed, including the independent
CPU/FP64 best response: GPU/CPU gaps differed by less than 0.000001 percentage
points. This smoke is a correctness check, not a learning result.

CUDA-graph and eager execution matched exactly for policies, sampled policies
and root value targets in the tested case. A representative early boundary
with 137 public nodes and 256 CFR+ updates measured:

| Simultaneous roots | Seconds | Roots/second | Peak allocated VRAM |
|---:|---:|---:|---:|
| 128 | 1.223 | 104.6 | 0.214 GiB |
| 512 | 2.492 | 205.5 | 0.505 GiB |
| 2,048 | 8.669 | 236.2 | 1.564 GiB |

The main run retains the 2,048 ceiling. These timings include graph construction
and are not a complete round ETA. Evaluation materializes the entire small
game and can cost more than collecting sampled training trajectories.

## Ten-round extension (4 November)

User requested ten additional training rounds without intermediate policy
evaluation, followed by evaluation of the final model. Resume round06 and its
four-round replay; train rounds07 through16 with the same settings. Evaluate
round16 with32 hidden seeds and independent CPU/FP64 best responses, regardless
of whether it improves on round05. Preserve the earlier final evaluation.
New final artifacts: `block_learning/final_round16/`.
Launcher: `scripts/extend_pbs18_block_learning.sh`; it first checks the resumed
skip-evaluation path in the separate smoke directory. Expected training time
roughly10min, final evaluation9min. The user selected32 rather than128 seeds
for this check; compare directly with the original32-seed round scores.
No other experiment is queued.

### What might limit the gap?

Six rounds do not establish a hard plateau. Approximate leaf values are a
plausible contributor, but several effects remain entangled:

- Targets bootstrap from the frozen network itself. Lower prediction error
  against these targets need not mean lower error against true game values.
- Search can encounter beliefs that differ from the sampled block-root data,
  including sparse ranges and deviations by an attacking opponent.
- Initial-root targets retain full visit weight, so roughly half the sampled
  fit mass is the opening PBS. Later state coverage may need better balancing.
- Local solves have256 updates, and evaluation mixes a finite set of sampled
  iterates. Both introduce error independently of network approximation.
- The matched-oracle result1.56093% used a depth-two opening with accurate
  terminal continuations and coherent complete-policy averaging. It did not
  repeat the identical neural-block deployment with only the leaf provider
  changed. Its improvement is suggestive, not an isolated measure of network
  error. The oracle curve was also still improving with solver iterations.

The extension first tests training duration without changing these factors.
If a plateau persists, separate more search updates with the network frozen
from value-error checks on beliefs actually queried by search; do not assume
that a larger network alone is the answer.

## Results

![Learning curve](../../figures/pbs18_block_learning_20261104.png)

| Round | Seed population | Exact gap | P1 win vs BR | P2 win vs BR | Collection min | Fit min | Evaluation min |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 32 | 9.36836% | 45.93456% | 44.69708% | 0.00 | 0.00 | 8.72 |
| 1 | 32 | 8.52843% | 47.12466% | 44.34691% | 0.71 | 0.20 | 8.70 |
| 2 | 32 | 7.66079% | 47.50235% | 44.83687% | 0.76 | 0.16 | 8.71 |
| 3 | 32 | 7.83625% | 46.79058% | 45.37317% | 0.77 | 0.19 | 8.72 |
| 4 | 32 | 2.91280% | 51.56403% | 45.52317% | 0.74 | 0.13 | 8.72 |
| 5 | 32 | 2.89635% | 51.91255% | 45.19110% | 0.73 | 0.18 | 8.72 |
| 6 | 32 | 3.60522% | 50.92903% | 45.46575% | 0.74 | 0.19 | 8.72 |
| 7 | not evaluated | — | — | — | 0.76 | 0.19 | 0.00 |
| 8 | not evaluated | — | — | — | 0.75 | 0.19 | 0.00 |
| 9 | not evaluated | — | — | — | 0.74 | 0.18 | 0.00 |
| 10 | not evaluated | — | — | — | 0.73 | 0.19 | 0.00 |
| 11 | not evaluated | — | — | — | 0.75 | 0.18 | 0.00 |
| 12 | not evaluated | — | — | — | 0.74 | 0.17 | 0.00 |
| 13 | not evaluated | — | — | — | 0.77 | 0.19 | 0.00 |
| 14 | not evaluated | — | — | — | 0.76 | 0.20 | 0.00 |
| 15 | not evaluated | — | — | — | 0.77 | 0.18 | 0.00 |
| 16 | not evaluated | — | — | — | 0.74 | 0.20 | 0.00 |

Final check: 2.459222% with 128 seeds, source `artifacts/pbs18_20261104/block_learning/round05`.

Independent CPU/FP64 verification: 2.459222%.

Final check: 2.323380% with 32 seeds, source `artifacts/pbs18_20261104/block_learning/round16`.

Independent CPU/FP64 verification: 2.323379%.

[Raw scores](../../data/pbs18_block_learning_20261104.json). Exact scores describe each finite population; no sampled-game confidence interval applies.
