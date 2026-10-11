# 30-claim training and evaluation on separate VMs

The RTX 5090 trains. The older VM evaluates saved policies with the stratified, belief-averaged depth-two best-response screen. Its score is a discovered lower bound on exploitability, **not** exact exploitability. Use the same 60 shards × 58 hand sweeps for comparable snapshots; a one-shard smoke result is not a useful comparison.

## Snapshot contract

The current run is one two-player W2048-regret/W1024-strategy configuration (one *arm*, not one player). Every **30 measured training minutes** it saves online-average, O4-refit-average, and current policies. Only the rolling resumable checkpoint stays on the 5090; it is not transferred for evaluation.

The trainer writes immutable `RUN_DIR/snapshots/NNNNm/<kind>/metadata.json` and `blobs.npz`. It writes `RUN_DIR/snapshots/NNNNm/READY.json` only after every policy in that snapshot is complete. The publisher sends only the O4 `average_policy` to the old VM, then sends a checksum manifest as `TRANSFER_COMPLETE.json`. The evaluator verifies hashes before queueing work. No trainer checkpoint is transferred.

The transfer uses a dedicated key on the 5090 and a restricted, write-only `policy-sync` account on the old VM. It does not put a personal SSH key or a Vast API key on either VM. The receiver is `/srv/liars_poker_eval_inbox`.

## Starting or resuming

On the 5090, from `/root/liars_poker`, start the trainer and the independent publisher:

```bash
bash scripts/start_cfr_plus_30_5090.sh
tmux attach -t cfr30_5090_train
```

The fixed run directory is `/root/liars_poker/artifacts/cfr30_5090_inverse_rebalanced_20261006`. Pause training with `touch /root/liars_poker/artifacts/cfr30_5090_inverse_rebalanced_20261006/PAUSE`; it finishes the iteration and saves a checkpoint. Remove that sentinel and rerun the launcher to resume.

On the old VM, from `/root/liars_poker_20261001`:

```bash
bash scripts/start_cfr_plus_30_incoming_eval.sh
tmux attach -t cfr30_incoming_eval
```

On the 5090, from `/root/liars_poker`, after the new training run exists:

```bash
bash scripts/start_cfr_plus_30_policy_delivery.sh /root/liars_poker/artifacts/NAME_OF_RUN
tmux attach -t cfr30_policy_delivery
```

Detach with `Ctrl-b d`. The publisher and evaluator are idempotent after process restarts: `TRANSFER_SENT.json` records completed sends, and completed evaluator shard files are reused. A VM restart kills tmux; rerun the corresponding launcher. A failed transfer leaves no receiver completion marker, so it cannot enter evaluation. Check `$RUN_DIR/policy_delivery.log` and `/root/liars_poker/artifacts/cfr_plus_30_incoming_evaluations/precise_evaluations/queue.log` for failures. Results appear in that evaluation directory's `summary.json`, `paired.json`, and `shards/`.

The evaluator is a **separate tmux session** from training and delivery. It evaluates only the O4 average. Each of the 60 shards has two independent seat jobs, giving 120 schedulable jobs. The launcher uses batched opponent queries on the older VM's RTX 4060 Ti and caps concurrency at six GPU workers. Eight workers caused one CUDA out-of-memory failure, so six leaves more VRAM headroom. Completed seat files combine into the existing shard format, so completed older shards are reused after a restart. Each seat job has a one-hour timeout and writes a progress sidecar. To stop it gracefully without stopping policy transfers, create `/root/liars_poker/artifacts/cfr_plus_30_incoming_evaluations/PAUSE_EVAL`; it finishes in-flight jobs, exits, and retains completed results. To resume later, remove only that sentinel and rerun `bash scripts/start_cfr_plus_30_incoming_eval.sh`. The old VM's overview dashboard is independent of this session.

Here, responder depth **2 counts the responder's decisions**. Search considers a responder action, the fixed opponent's response, a second responder decision, and that opponent's response. If the opponent raises again at the horizon, the search assumes the responder calls. Evaluation then scores the resulting receding-horizon responder through complete games. For this spec, one 58-sweep shard covers 35 responder hand classes per seat, or 4,060 sampled hand trajectories across both seats.

The evaluator defers new shards whenever the old VM has less than 15 GiB available RAM. This protects unrelated CPU work; its tmux session may be running but waiting for memory. The queue log shows pending and active shard counts.

On the laptop, `./scripts/tunnel_vm_dashboards.ps1` forwards the two-VM overview to `http://127.0.0.1:18765` and this run's dashboard to `http://127.0.0.1:18774`. Restart a previously running local tunnel to pick up the new ports. Only completed 30-shard evaluations should be compared; scores are discovered lower bounds, not exact exploitability.

The policy archive copied from the old VM to the laptop is separate from this live inbox. It contains saved policies and small provenance files, not resumable trainer states or large training logs.

## Old VM policy archive (2026-10-06)

`artifacts/vm_old_20261006/` is the extracted long-term copy. `artifacts/old_vm_policies_20261006.tar` is the original archive; its SHA-256 is `546eaef9cb38f827e71943a984f5dfac58a8cd3d853876ea80e8472e9a10a9e2`. The archive contains 3,834 saved policies and 8,041 files. Every extracted file matched the manifest SHA-256, and every source `blobs.npz` passed a ZIP integrity check. The old VM still retains its saved policies. Twelve resumable checkpoint `.pt` files (22.245 GiB) and the temporary transfer tar were removed from the old VM, leaving about 35 GiB free. Small experiment fit/resume state files and training logs remain there; they are not part of the laptop policy archive.
