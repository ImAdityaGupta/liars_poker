# 69 claims: would bigger networks or bigger GPUs help?

**Status:** proposal, 19 October 2026. Nothing here has run. It collects what we already know about two linked questions and lists measurements that could answer them. The order, the exact sizes and whether to rent anything are for whoever runs it to decide.

## Why ask now

Several recipe changes have not moved the 69-claim floor:
- wider trees (W16);
- more regret steps (F480);
- a higher LR (L6);
- two suffixes per expanded claim, with fewer roots (S8X2) and with about D8M's roots (K24 early). Neither got below D8M's best window; see the [target-accuracy note](2026-10-18_13-08-27_69_claim_target_accuracy_and_variance_sources.md).
- a 16,384-row regret batch, a lower regret LR, or both ([late batch and LR forks](2026-10-19_18-00-00_69_claim_late_regret_batch_lr_forks.md)). The larger batch alone gained about 0.0007 against its control, which only brings it level with D8M's best window.
- exact CALL averaging at the first two CALL opportunities ([CALL2](2026-10-19_03-00-00_69_claim_two_opportunity_call_averaging_fork.md)): about 0.0008 better than its control per iteration, at 2.15 times the time per iteration, and still 0.0017 above D8M's best window.

All of them kept the same three networks:

| Network | Hidden sizes | Role |
| --- | --- | --- |
| Regret | [2048, 2048] MLP | cumulative regrets |
| Strategy (online and O4) | [1024, 1024] MLP | **the published average policy** |
| Q | hidden 256 | action-value baselines |

The regret network has the same width as the best 30-claim recipe, in a game with far more information sets. We have never tested capacity at 69 claims.

Hardware has not been looked at since a 30-claim benchmark on 12 October. That benchmark found little benefit from larger GPUs. The current workload is different enough that the conclusion may not carry over. The two questions are linked: bigger networks shift work towards dense matrix multiplication, which is where larger GPUs are much faster than a 5090.

## What we already know

**Hardware at 30 claims** ([single-GPU root throughput](../30_claim/2026-10-12_22-39-34_30_claim_single_gpu_root_throughput.md)):
- An H100 SXM matched an RTX 5090 at a 4,096-root batch.
- An H200 was about 20% faster at a 16,384-root batch.
- Rental prices: 5090 $0.54/h, H100 $1.76/h, H200 $4.28/h.
- The batch sweep did change the trainer's real traversal batch (`trainer.traversal_batch_size`).
- It was a short, early-training, traversal-only test.
- An H100 has roughly 4–5 times the 5090's dense tensor throughput and about 1.9 times its memory bandwidth. Seeing no speed-up suggests that workload was limited by neither. Python layer loops, kernel launches and host syncs are plausible limits, but nobody has profiled them.

**Microbatches at 69 claims** ([LR screen, implementation section](2026-10-14_07-19-33_69_claim_small_budget_expansion_lr_screen.md)):
- Raising traversal microbatches from 128 roots to 512–1,024 sped traversal up 1.1–2.25 times in a short pilot, where memory allowed.
- C30, the screen arm closest to today's full-first schedules, ran out of memory at 256 and stayed at 128.
- D8M and S8X2 log 128-root traversal microbatches and peak at about 24–25 GiB of the 5090's 32 GiB. The full first-decision expansion makes the frontier large.
- Memory may therefore be what keeps the microbatch small on this card. The 30-claim benchmark never hit that constraint.

**Where an iteration's time goes now** (training logs, 18 October):

| Arm | Edges/iteration | Total | Traversal | Regret fit | Strategy fit |
| --- | ---: | ---: | ---: | ---: | ---: |
| S8X2 | 8M | 2.8 s | 1.9 s | 0.6 s | 0.3 s |
| S8X2_K24_EARLY | 24M | 6.7 s | 5.7 s | 0.8 s | 0.2 s |

- Each O4 snapshot adds about 2 minutes. It is fitted on the 8M-row strategy reservoir: 5,000 steps × 16,384 rows, warm-started from the online strategy network.
- One `nvidia-smi` sample during S8X2 read 38% utilisation. That is a single reading, not a profile.

**Fitting is noisy** ([frozen fitting audit](2026-10-18_13-05-13_69_claim_early_vs_late_frozen_regret_fit.md)):
- The production regret fit (120 steps × 4,096 rows) increased held-out target MSE at both an early and a late checkpoint.
- Four times as many steps did not help.
- A 16,384-row batch largely removed the damage, at 0.9 s per player instead of 0.3–0.4 s.
- Online fit error stays above the change requested: e/n is about 1.02–1.12 across arms.

So noise in labels and minibatches is a live explanation for the floor, separate from capacity.

**Capacity elsewhere:** at 30 claims, a wider regret network (W2048 against W512) helped a lot. That lesson is from a much smaller game at a different stage. It is a reason to test capacity here, not evidence that it binds.

## How the two questions connect

- **Today's recipe:** a larger GPU probably buys a modest, memory-driven traversal speed-up from bigger microbatches. Its extra arithmetic would mostly sit idle. At about three times the price, it is unlikely to pay for itself unless the profile shows something we have missed.
- **Bigger networks, larger fit batches, or both:** the arithmetic grows quickly:
  - traversal inference over roughly 80k frontier rows per microbatch;
  - 120 regret fit steps per player;
  - O4.

  On a 5090, a network with four times the parameters could roughly quadruple fitting time and noticeably slow traversal. On an H100 or B200, much of that would be absorbed.
- **The deciding question:** is capacity actually binding? Part of that can be answered offline on the 5090 we already rent.

## Questions and possible measurements

Roughly cheapest first. Each is framed as a question, with one way it could be measured.

### 1. Is the published average policy limited by its own network?

The score we report is the O4 average network. It is [1024, 1024], half the regret network's width, and it must represent a time-average of many different current policies.

**Measurement:** refit O4 on one frozen strategy reservoir with a few architectures and score each with the depth-one CALL evaluator on paired games. Candidates:
- the production [1024, 1024];
- [2048, 2048];
- something deeper, for example residual blocks with LayerNorm.

Good reservoirs: D8M's best-scoring snapshot, 42,752, and a late one.

**Caveats:**
- O4 is warm-started from the online strategy network, so a new architecture cannot reuse it. The fair control is a **fresh-initialised fit at production width**, not the published snapshot. Fresh initialisation alone may change the score.
- The refit-to-refit spread is about ±0.001, so more than one seed per architecture may be needed.
- No training changes. Each refit is minutes of GPU time plus evaluation.

**Reading the result:**
- If wider or deeper O4 networks score clearly better on the same reservoir, part of the floor is in the averaging step. We could take that gain immediately, independent of the regret recipe.
- If they don't, the average network isn't the constraint.

### 2. Is the regret network capacity-limited, or noise-limited?

The frozen audit's A/B datasets, or fresh ones from the same checkpoints, allow a direct comparison. Compare training (A) and held-out (B) error for a few widths and depths, for example 2048×2, 4096×2 and 2048×4, ideally at the larger fit batch.

| Outcome | Interpretation |
| --- | --- |
| A and B both improve with size | capacity matters |
| Only A improves | the bigger network is fitting noise |
| Neither improves | optimisation or labels are the issue |

**Caveats:**
- A different architecture cannot be warm-started from today's network. The comparison needs either fresh fits to the same targets or a function-preserving initialisation, such as Net2Net-style widening or distillation from the current network. Fresh fits to cumulative targets answer a slightly different question from the warm-started online update. Both are informative.
- Watch held-out B, not just A. A bigger model with the same small, noisy minibatches could fit more of the noise.

### 3. Where does the 5090's time actually go?

Profile a few late iterations on the current trainer, for example with the torch profiler or Nsight Systems plus `nvidia-smi dmon`. Separate:
- GPU-busy time from idle gaps;
- traversal from fitting;
- kernel-launch and synchronisation overhead from arithmetic.

Large idle gaps would point to software fixes that help on any GPU, such as fewer host syncs, CUDA graphs or `torch.compile`, before hardware. A short sweep of traversal microbatch sizes on a late checkpoint, at 128 and at whatever fits, would show how much the 5090's memory limit costs today.

### 4. What would a larger GPU buy for the workload we would actually run?

If questions 1–3 point towards bigger networks or larger batches, a single short rental could measure:
- the late 69-claim workload with the microbatch pushed to the card's memory limit;
- the production networks and one larger candidate;
- production and larger fit batches.

Compare **cost per 1B sampled edges and per O4 snapshot**, not roots per second. Use a frozen late checkpoint so the workload is the same across cards. Candidates are an H100 80 GB, H200 or B200; prices and availability move, so check them at the time.

### 5. Architecture beyond width and depth

Residual MLP blocks with normalisation are the standard way to go deeper safely. More structured choices are possible but are larger projects, worth considering only if the earlier questions show capacity binds:
- sequence models over the bid history;
- output heads that share structure across the 69 (count, rank) claims.

## Things to keep in mind

- **Compare at matched work.** Bigger networks cost more per iteration and per edge. Compare continuations by cumulative edges *and* measured training time, as with the other forks.
- **Optimiser settings interact with size.** LR, fit batch and step count may need retuning at a new width. The 30- and 18-claim results on lower LRs and the frozen audit's batch result are relevant.
- **Changing width mid-run needs a plan.** Width changes break warm starts. A fresh run from scratch is expensive at 69 claims; widening or distilling from an existing checkpoint is cheaper but adds its own uncertainty.
- **Watch memory.** Wider networks raise both parameter and activation memory during traversal, on a card already near its limit. That may force smaller microbatches on a 5090, which is itself part of the hardware question.
- **The evaluator is a restricted responder.** Depth-one CALL is a lower bound on exploitability. A gain there need not transfer to J: D8M's best depth-one snapshot gained only +0.02 points against J.

## Not decided here

- Whether to do any of this before the current suffix-repeat runs finish.
- Which reservoirs and checkpoints to use.
- Exact architectures and seeds.
- Whether to rent.

Results, if any, go below.

## Results

None yet.
