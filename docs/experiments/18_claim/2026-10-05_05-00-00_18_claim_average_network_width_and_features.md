# 18-claim: average-network width and features (shadow averagers)

**Status: planned (5 October 2026).** Uses the base recipe of the [neural recipe ablations](2026-10-05_03-05-34_18_claim_neural_recipe_ablations.md).

## Summary

- **Question.** Is the average network limited by its **width** or by its **inputs**? Would a wider averager, or one given the claim-probability features, average a long run better?
- **Design.**
  - One run, **C\***: the ablations' control recipe, with **five average networks** trained side by side on the same strategy data.
  - Each averager gets its own online training and its own **warm** O4 refit at every snapshot.
  - The average network never affects play or regrets, so all five see an identical trajectory: a paired comparison with no run-to-run noise between averagers.
- **What it decides:** the average network's width and inputs for the next 30-claim run. It also splits any feature gain in the ablations' arm F into the averager's share and the regret network's share.

## Why not test this offline

The obvious design is to take a finished run's reservoir and fit variants to it. That doesn't work, for two reasons:

- **No warm start.** O4 warm-starts from the run's online network. There is no online network with a different width or different inputs, so every variant would need a **fresh** fit.
- **Fresh fits fail on long runs.**
  - In Part A, on checkpoints up to 4k iterations, fresh 40,000-step fits (F40k) matched warm O4: 1.09–1.22× exact.
  - On `exact4096` at 31.5k iterations, F40k scored **2.30×**, against warm O4's 1.24× ([long-run check](2026-10-02_12-29-46_18_claim_average_fit_long_run_check.md)).
  - A fresh fit sees only the records still in the reservoir. The warm start also carries everything the online network learned from records evicted since.

So the variants have to be trained during a run, as the real averager is.

## The run

**C\*: the ablations' arm C, unchanged.** That is:
- bootstrapped 512×512 regret network;
- K ramped by iteration from 512 to 16,384 over 20,000 iterations;
- 8M-record reservoirs per player, in CPU memory;
- six online average steps per iteration;
- O4 at every snapshot;
- seed 17, 20,000 iterations.

The setting table is in the [ablations doc](2026-10-05_03-05-34_18_claim_neural_recipe_ablations.md#the-base-setup). The only addition is four extra averagers:

| Averager | Width | Features | Role |
| --- | --- | --- | --- |
| **A1** | 256×256 | no | C\*'s own averager, identical to C's. The baseline. |
| **A2** | 256×256 | yes | Features alone |
| **A3** | 512×512 | no | Width |
| **A4** | 1,024×1,024 | no | Width |
| **A5** | 512×512 | yes | Width and features |

**Same treatment for all five:**
- every online step draws **one** reservoir batch, and all five averagers take a step on it;
- each has its own Adam state;
- at each snapshot, each gets its own warm O4 refit (5,000 steps per player, batch 16,384, cosine `1e-3` → `1e-5`), starting from its own online network.

**Features** are the ablations' claim-probability features: p_c(h) for each claim, plus p_last. They are computed from each record's stored rank counts at fit time, so the reservoir stores nothing extra.

**A free extra measurement.** A1 runs the same recipe as the ablations' arm C. GPU nondeterminism means the trajectories won't be identical, so **C against C\*'s A1 estimates run-to-run noise** for the ablations: how big a difference between arms needs to be before it means anything.

## Measurements

**Snapshot every 500 iterations** (41 including the final iteration). At each:
- exact exploitability of all five O4 averages, split by seat (v* = 0.5373);
- exact exploitability of all five online averages;
- exact exploitability of the current policy, once;
- for each averager, the O4 loss on a fixed held-out sample of 1M reservoir records. That separates "fits the data better" from "plays better".

Report everything **paired**: each averager's exploitability divided by A1's at the same snapshot.

## How to read the results

| Observation | Meaning |
| --- | --- |
| A3/A4 consistently below A1 (ratio under about 0.9 over the last 10 snapshots) | The averager is capacity-limited. Widen it at 30 claims, where the strategy is far more complex. |
| A3 ≈ A4 < A1 | 512×512 is enough at 18 claims. Go wider at 30 claims, in proportion. |
| A2 below A1 | Features help the averager. Use them in the 30-claim averager whatever arm F shows. |
| A5 below both A2 and A3 | Width and features add up |
| No averager differs from A1 by more than about 5% | The averager is not the limit at 18 claims. Its remaining error is reservoir coverage, the earlier diagnosis. |
| Wider averagers fit the held-out loss better but don't play better | Better fit of the reservoir isn't what matters. Points again at what the reservoir contains. |

**Splitting arm F's effect.** If arm F (features in both networks) beats C by some ratio:
- A2/A1 is the share due to the averager;
- the rest is the regret network's share.

## Cost

| Part | Estimate |
| --- | --- |
| Run itself | As arm C: about 4 hours alone |
| Extra online steps (four more averagers, six steps each per iteration) | Perhaps 10–30 ms per iteration, about 5–10 minutes over the run |
| O4 refits per snapshot | About 20 s at 256×256 (A1, A2), about 40–60 s at 512×512 (A3, A5) and a few minutes at 1,024×1,024 (A4). About 5 minutes per snapshot in all, so about **3.5 hours** over 41 snapshots. |
| **Total** | **About 6–8 hours** alone |
| Exact evaluation | 11 policies per snapshot × 41 × about 25 s, about 3 CPU-hours |

If the refits slow the run too much, refit A3–A5 at every second snapshot. Comparisons then use only snapshots where all five were refitted.

**GPU memory:** the reservoirs live in CPU memory, so C\* needs about 1.5–2 GB on the GPU: the regret network, five averagers with their Adam states, and O4's transient batch. It can run alongside the ablation arms, with its refits staggered against theirs.

## Implementation notes for Codex

- **Runner:** the ablations runner in its arm C configuration, plus a list of averagers. Each averager has:
  - an encoder flag (features on or off);
  - its own hidden sizes;
  - its own online optimizer.
- **Online steps:** sample one reservoir batch per step and pass it to every averager. Build the feature columns for A2/A5 from the batch's rank counts on the GPU.
- **O4 refits:** run them one averager at a time, each warm from its own online network, on the same 5,000 sampled batches (fixed seed per snapshot). That keeps the comparison paired.
- **Snapshots:** save every averager's O4 and online policies under `<snapshot>/<averager>/`. Evaluate them all exactly on CPU workers. Delete them after evaluation, except the final snapshot.
- **Checkpoints:** include all five online networks and their optimizer states. These are small next to the reservoirs.
- **Policy payload:** record each averager's encoder flag, so `NeuralPolicy` and the batched best-response solver build the right inputs when loading it.
