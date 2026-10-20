# 69 claims: full own-action expansion pilot

## Question

How much work does full own-claim expansion create on one RTX 5090 before attempting a long 69-claim run?

## Method

`scripts/benchmark_cfr_plus_69_full_expansion.py` uses the same 69-claim `GameSpec` as `scripts/run_cfr_plus_69_claim_adaptive.py`, 2048×2048 regret networks, a 512×512 strategy network, GPU-native streaming traversal, and one sampled opponent action per opponent node. The comparison changes only the own-claim cap: 16 at every own decision versus no cap. `CALL` is handled by the traverser in both cases. The networks are **randomly initialized**; this is a workload smoke test, not a trained-policy benchmark.

Each case starts a fresh process and samples 1, 4, 16, or 64 roots for one traverser seat. All cases use seed 17. A 45-second timeout bounded the largest runs; all completed. Traversal uses a 65,536-row live budget and edge chunk, so the large frontiers are streamed through the network. Profiling is enabled. Records are computed and counted but **not inserted into replay** (`commit_records=False`), and no network fitting or checkpoint writing is timed. Replay capacities in this benchmark are deliberately tiny because they are unused.

Raw per-depth logs: `artifacts/benchmark_69_full_20261013/`.

## Results

At 64 roots per seat:

| Traverser | Own claims | Traversal seconds | Expanded claim edges | Regret records | Peak reserved GPU memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| Player 1 | cap 16 | 0.80 | 438,362 | 219,542 | 1.98 GiB |
| Player 1 | full | 5.97 | 14,021,682 | 7,010,922 | 2.27 GiB |
| Player 2 | cap 16 | 0.67 | 107,587 | 53,841 | 1.35 GiB |
| Player 2 | full | 1.19 | 1,678,554 | 839,751 | 2.00 GiB |

Together, full expansion produced **15.70 million** expanded claim edges versus **0.546 million** with cap 16: about **29 times** as many. The timed traversal was **7.16 versus 1.46 seconds**, a **4.9×** difference at this very small batch. GPU launch and fixed per-depth costs are substantial at 64 roots, so the time ratio will not remain 4.9× at 1,024 roots.

The 1-, 4-, and 16-root runs all completed. At 16 roots, player 1 full expansion generated 3.72 million edges in 2.07 seconds; player 2 generated 0.51 million in 0.81 seconds. The row budget kept observed peak reserved memory below 2.3 GiB even at 64 roots, but the full player-1 search reached 3.62 million aggregate rows at depth 11 across its row splits. A large unsplit traversal batch is therefore not implied to fit in 32 GiB.

## Projection and limits

If 1,024 roots **per player** were processed as sixteen independent 64-root microbatches with similar work, full expansion would take about **114 seconds of traversal per outer iteration** on this 5090. Scaling the change from 16 to 64 roots gives roughly **90 seconds**, so an order-of-magnitude estimate is **1.5–2 minutes for traversal alone**. This is not a measured 1,024-root iteration. Network fitting, actual replay insertion, validation, and policy changes can increase or decrease the realized time. The random policies in this pilot can have very different game lengths from trained policies.

At the observed 64-root record rate, 1,024 roots per player would generate about **126 million regret records** and **251 million strategy records** in one iteration. The old adaptive recipe has a 16-million-row regret reservoir and 2-million-row strategy reservoir per player. In particular, the projected player-1 regret records exceed its reservoir capacity about sevenfold. Full expansion with those unchanged settings would spend considerable time generating rows that cannot all be retained. A practical full-expansion run needs explicit microbatching, replay-budget decisions, and a second timing with record insertion enabled before any cost or convergence claim.

This pilot shows why the own-action expansion question matters: removing the cap is mechanically possible for tiny root batches, but the reached tree expands far more than the cap ratio at any one node suggests.
