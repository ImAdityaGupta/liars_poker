# 30-claim average-network width: RTX 5090 feasibility

## Question

The first 30-claim run used 512×512 **average-strategy** networks, alongside either 512×512 or 2048×2048 **regret** networks. Can the averager grow to 1024×1024 without materially slowing training or exhausting GPU memory? This is a hardware and throughput check, **not** a policy-quality comparison.

## Method

`scripts/benchmark_cfr_plus_30_average_width.py` loaded the trained W2048-regret checkpoint on an otherwise idle 32-GiB RTX 5090. For each average width, it ran four **unsaved** CFR+ iterations at `K = 16,384` roots per player, traversal batch 1,024, and six online average-fit steps per iteration. The 1024-wide models embed the 512-wide models with zero-padded hidden layers; their initial output differed by at most `1.2e-5` on the checked inputs. This keeps the traversal policy initially comparable, while exercising the wider network's dense computation and memory footprint.

Separately, it sampled the checkpoint's 4M-record CPU strategy reservoir with the O4 fit batch of 16,384, weighted cross-entropy, and Adam. It measured 80 optimizer steps for both widths and then completed **5,000 steps for player 1** at width 1,024. The real hourly O4 fit performs 5,000 steps for **each** player and uses a cosine learning-rate schedule; the schedule changes little about step cost. This screen did not serialize a policy or modify the checkpoint.

## Results

The online timings average iterations 2–4, excluding initial warm-up. These small differences are timing noise, not an apparent speed advantage for the wider model.

| Average width | Full iteration | Six online fit steps per player | Peak reserved VRAM, full trainer |
| ---: | ---: | ---: | ---: |
| 512×512 | 2.512 s | 0.0223 s total | 17.75 GiB |
| 1024×1024 | 2.506 s | 0.0218 s total | 17.87 GiB |

| Average width | O4-style step, batch 16,384 | Projected 5,000 steps × two players | Peak reserved VRAM, isolated fitter |
| ---: | ---: | ---: | ---: |
| 512×512 | 4.23 ms | ~42 s | 0.27 GiB |
| 1024×1024 | 4.69 ms in a full 5,000-step player-1 fit | ~47 s | 0.60 GiB |

The 1024-wide **player-1** 5,000-step fit completed in about **23.4 seconds** of measured optimizer steps. The two-player time is a projection, not a timed end-to-end O4 job: loading the staged reservoir, fitting player 2, and publishing the policy add time. The fitter runs only after trainers exit, so its 0.60-GiB peak is not added to the live trainer's peak.

## Decision

**Yes: 1024×1024 is feasible on the RTX 5090 with this 30-claim recipe.** It had negligible measured effect on ordinary iteration throughput, completed a full one-player O4 budget, and showed ample memory headroom. This does **not** establish that it produces a better average policy. A fair quality test needs both widths trained online on the same strategy records and separately warm-refitted at snapshots; widening a finished 512-wide network cannot recreate its missing training history. The planned [18-claim shadow-averager experiment](../18_claim/2026-10-05_05-00-00_18_claim_average_network_width_and_features.md) describes that paired design.
