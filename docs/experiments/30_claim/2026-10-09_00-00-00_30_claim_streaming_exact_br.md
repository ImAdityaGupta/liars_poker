# Streaming exact best response for the 30-claim policy

## Question

What is the exploitability of the 1110-minute O4 average policy from the 30-claim RTX 5090 learning-rate fork? Its depth-2 search score is a lower bound, not an exact best response. Depth-3 search would still be a lower bound. Here both responder seats are solved over every legal claim history without a search horizon, sampling, or probability pruning.

## Method

The public histories are strictly increasing sequences of claim IDs. Each history has one parent, obtained by removing its last claim. The dense solver allocates a policy table for all `2^30` histories; the new solver instead solves bounded subtrees and keeps only their root return vectors. At each opponent node it queries the saved neural policy for every opponent hand, multiplies the opponent-hand reach by each action probability, and sums action returns. At each responder node it chooses the best action independently for each responder hand. Terminal calls integrate exactly over compatible opponent hands. The policy is queried on a GPU in batches; it is never compiled to a dense table.

The first nine claim IDs define a small top tree. Every transition to claim 9 or later starts an independent subtree of at most `2^20` histories. Each subtree returns win mass and total mass for all 35 responder hands. Workers write disjoint results into disk-backed arrays, with a completion flag written only after values are flushed. The top tree combines completed subtrees in reverse order. The two seat values sum to `1 + exploitability` under this project's convention. There are exactly `2^30` public histories to account for per seat; checkpointing avoids retaining them all in RAM.

This is exact with respect to the saved finite-precision neural policy's action probabilities, apart from ordinary floating-point roundoff. It does not certify the real-number weights of the network to arbitrary precision.

## Validation and profiling

On a six-claim game, both the full-subtree method and the checkpointed parallel frontier match `br_exact_dense_to_dense.py` for both seats on a nonuniform neural policy. A separate dense-policy check also matches, and an arbitrary-prefix check matches the recursive exact solver's mass and win vectors. On the selected 30-claim policy, the GPU profiler solved one million histories in about 21 seconds on an RTX 5090. This is a throughput measurement, not a reliable whole-run time estimate: task size, seat, concurrency and I/O differ.

## Run

- Policy: `artifacts/cfr_plus_30_5090_archive/extracted_policies/cfr30_5090_export_20261007/cfr30_5090_lr1e4_fork_0210_20261006/snapshots/1110m/average_policy`
- Rental: Vast instance `54932914`, RTX 5090, approximately `$0.586/hour`, 48 effective CPU cores, 126 GB available RAM, 70 GB disk.
- Instance `54932914` was destroyed after the completed arrays, summary, and logs were copied and verified locally. The earlier unused rentals `54883574`, `54910126`, and `54912688` were also destroyed; their policy/results backups were already on the laptop.
- Remote session: `cfr30_exact`; remote run directory: `/root/liars_poker/artifacts/cfr30_exact_1110m`.
- Started at two workers per seat. After profiling showed one CPU core occupied per worker and ample RAM/VRAM headroom, paused and resumed at six workers per seat. The original modulo assignment grouped all claim-9 boundary tasks on one worker when using seven workers per seat. At about 88% completion, paused and changed assignment to distribute each boundary-claim level by parent ID. Finished tasks remain valid across these changes.
- Code: `liars_poker/algo/br_exact_streaming.py`, `scripts/run_cfr_plus_30_exact_streaming.py`, `scripts/launch_cfr_plus_30_exact_streaming.sh`.
- Progress: `cd /root/liars_poker && .venv/bin/python scripts/run_cfr_plus_30_exact_streaming.py status --policy-dir policy --output-dir artifacts/cfr30_exact_1110m --max-suffix-claims 20 --device cpu`.
- Graceful pause: `touch /root/liars_poker/artifacts/cfr30_exact_1110m/PAUSE`; workers finish their current subtree and flush completed tasks. To resume after all workers exit, remove `PAUSE` and launch `scripts/launch_cfr_plus_30_exact_streaming.sh` again in `tmux`.

## Result

All 10,752 boundary tasks per seat completed, covering all `2^30` public histories per seat after the top tree was combined. The final result is in `artifacts/cfr30_exact_1110m/summary.json`.

| Metric | Exact BR | Depth-2 estimate |
| --- | ---: | ---: |
| `p_first` | 0.512552 | 0.509221 |
| `p_second` | 0.504648 | 0.503226 |
| Exploitability | **0.017200** | 0.012447 ± 0.002847 (95% Monte Carlo half-width) |

The point estimates differ by about 0.00475 for this policy: encouragingly small in absolute terms, though about 28% of its exact exploitability. Both seat estimates are below their exact counterparts, as they should be in expectation. The depth-2 confidence interval covers sampling noise around its *own* expected score, so the precise expected depth-2 gap is uncertain; the 1110-minute policy was also selected after viewing the depth-2 snapshot curve. We cannot infer how well depth-2 approximates BR for other policies from this one comparison.

## Depth-one follow-up (22 October)

The same saved policy was scored with a depth-one responder: it plans one of its own decisions, assumes it calls at its next opportunity when planning, and is then evaluated through complete games. The scorer uses the same 99 shard IDs, 58 hand-weighted sweeps per shard and seat, and terminal opponent-hand averaging as the depth-two screen. Results and individual shards are in `artifacts/cfr30_depth1_1110m/`; the reproducible runner is `scripts/evaluate_cfr_plus_30_depth_one.py`.

| Responder | Discovered exploitability | 95% Monte Carlo half-width |
| --- | ---: | ---: |
| Depth one | **0.007691** | 0.002463 |
| Depth two | 0.012447 | 0.002847 |
| Exact BR | 0.017200 | None |

Depth one minus depth two is **-0.004755 +/- 0.002921** on the paired sweeps. Depth two therefore found substantially more exploitation on this policy; depth one recovered about 45% of the exact score versus about 72% for depth two. These intervals measure game-sampling noise, not how far either depth-limited responder is from an exact best response.

The completed arrays, manifest, worker logs, and result were copied to the laptop and SHA-256 checked against the VM. Recombining the copied arrays independently on the laptop CPU reproduces both seat values within `2e-9` of the GPU-side result. The small difference comes from CPU/GPU evaluation of the neural policy at the top of the tree.
