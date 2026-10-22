# 69 claims: clean cheap-responder P-series restart

**Started 21 October 2026 at 04:56 UTC** on the existing Vast RTX 5090
(instance `55757575`). The VM remains running. This run uses a fresh artifact
directory, `artifacts/cfr69_guarded_first_response_clean_cheap_20261021/` on
the VM. Old R1-and-later columns and responder choices are excluded.

**Later status:** The worker was paused after P01 with 32 R1 value columns.
The [batching and parallel-root pilot](2026-10-21_05-35-00_69_claim_r1_batching_parallel_pilot.md)
measured the optimized path, which was then applied to the resumed run below.

## Why restart

The old batched `OverlayResponder` looked ahead using B's P1 probabilities at
saved response rows, even though whole-game evaluation played the saved rows.
Fresh R1 and later menu responders were built through that path. Consequently
the old P02-P04 training columns are compromised, beyond the previously
withdrawn evaluation scores. R0 is constructed against P22+B with an empty
response-row overlay, so this bug does not apply to R0. A new unit test checks
that empty-overlay R0 chooses exactly the same opening replies as the plain
batched depth-one responder. The saved-row batched prefetch regression test also
passes.

## Run design

- P0 is P22 on the opening, followed by B everywhere.
- Resolve the same balanced 100 first-response public roots with the guarded
  CFR+ gadget, 500 iterations per root. Elsewhere and after the resolved P1
  reply, P1 uses B.
- Initial continuation menu: B, J, always-call, and a **full** depth-one R0
  responder to P0. The initial fixed columns were reused after auditing as
  described below.
- After each P_i, generate a **corrected full-game depth-one** P2 responder
  R_i. Score P_i against R_i in whole games using 16 replicates of 8,192 games.
  Add R_i to the menu for the next solve.
- To acquire R1 and later continuation value columns cheaply, R_i makes its
  first P2 decision after the resolved P1 action, then B plays later P2
  decisions. The sampled leaf values use eight replicates per hand pair and
  action. R0 retains its full depth-one continuation.
- The run is unbounded and stores each completed root policy, iteration summary,
  value column, status, and progress log. The worker is in tmux session
  `cfr69_guarded_clean_cheap_optimized`.

The new schedule is selected with `CFR69_FIRST_ONLY_FROM=1`; the old script
default remains 3. The run launcher is
[`start_cfr69_guarded_resolve_clean_cheap.sh`](../../../scripts/start_cfr69_guarded_resolve_clean_cheap.sh).

## Initial-column speedup, 05:13 UTC

Rebuilding full R0 continuations took approximately 75–100 seconds per root,
while B and J each took about six seconds. This was the one-time setup cost;
the earlier 20–30-minute estimate concerned adding a **new cheap R_i column**
after the initial menu existed. The worker used batched GPU inference, but R0
choice caching and traversal left one CPU core busy and GPU utilization low.

The old and new manifests have identical P22, B, and J input hashes, 100-root
panels, and rollout counts. B/J columns compared byte-for-byte equal. Across
seven newly recomputed R0 roots, the old R0 arrays agreed to floating-point
precision except one hand-pair value at one root; that difference affected
roughly one part in a million of that root's entries. The old R0 has no response
overlay and is unaffected by the discovered bug. We therefore copied **274
missing B/J/R0 files** from the old run into the fresh directory, preserving
**26 new files** already computed. No R1-or-later file was copied. The worker
then completed the 100 P01 solves and entered fresh-responder evaluation.

## Monitoring and interpretation

The dedicated dashboard is at **http://127.0.0.1:18787/** on the laptop,
through the hidden SSH tunnel started for this run. If the tunnel disconnects,
run [`tunnel_cfr69_clean_cheap_dashboard.ps1`](../../../scripts/tunnel_cfr69_clean_cheap_dashboard.ps1).
It displays P1 win rate against each policy's *own* corrected fresh depth-one
responder, game-sampling intervals, root progress, and a score graph. Because
the attacker changes with each policy, those scores are a useful approximate
benchmark, not a monotonic objective or exact exploitability.

The new run's P0 check is **46.1888% P1 wins** over 131,072 games, with an
approximate game-sampling 95% interval of **[45.9267%, 46.4510%]**. The previous
higher precision corrected estimate was 45.9225%. The scores are close, but
the new smaller check does not exactly reproduce that estimate; the R0 parity
test, empty overlay, and identical P22/B input hashes are the stronger checks
that the old response-row bug cannot affect R0. The first fresh policy result
has not yet completed as of this note.
# Optimized continuation collection, 21 October 2026

After P01, the run was paused with 32 of 100 R1 root columns complete. The
first-only R1+ continuation collector now precomputes the depth-one P2 choice
for every `(next claim, P2 hand)` at a public root and keeps that small table on
the GPU across the eight seeded rollouts. Four persistent processes own
disjoint root subsets, retain their model and responder across roots, and save
each column atomically. The parent reports completed column files and checks
worker exit codes. Existing R1 columns are reused; no old R1+ columns were
copied into this run. The full fresh depth-one responder evaluation, eight
replicates per leaf, and guarded CFR+ solve remain the same.

The original stopped worker was replaced by a resumable process in tmux
`cfr69_guarded_clean_cheap_optimized`, with `CFR69_RESUME=1`,
`CFR69_FIRST_ONLY_FROM=1`, and `CFR69_COLUMN_WORKERS=4`. It uses the same run
directory, `artifacts/cfr69_guarded_first_response_clean_cheap_20261021`, on
instance `55757575`. The dashboard is still at `http://127.0.0.1:18787/`.
The VM remains running.

## Memory interruption and resume, 21 October 2026

The worker exited during P5's fresh responder evaluation after P4 and all 100
R4 columns had been saved. The container's `memory.events` recorded an OOM
kill, and `memory.peak` reached its 135 GiB cgroup limit. The runner retained
each prior responder and rollout engine even after its column was complete;
those lookahead caches accumulated across meta iterations.

The runner now releases each completed responder and engine, loads existing
baseline scores and completed columns directly on resume, and skips needless
worker launches for complete columns. P5's unsummarized root policies are
recomputed from the saved P4 state. A tmux supervisor restarts the unbounded
run from saved artifacts after an unexpected exit, with a short-failure limit
and dashboard markers for restart or repeated failure. The resumed worker was
running again at 12:35 UTC; container memory was 4.7 GiB during the P5 solve.

## File limit interruption and score trend, 21 October 2026

The worker subsequently stopped after P7 when saved-column memmaps exceeded
the container's soft limit of 1,024 open files. The supervisor retried three
times and then displayed `stopped`. The hard limit is 1,048,576, so the
supervisor now raises its inherited soft limit to 65,536. On restart, the P8
solve began normally with 1,037 descriptors open and about 8 GiB of container
memory. P1 through P7 summaries and value columns were preserved.

The fresh depth-one P1 win rates show little policy gain: P22+B baseline was
46.189%, while the best completed iteration through P7 was P6 at 45.748%.
P7 was 45.692%. Nearby P-series game-sampling intervals overlap, but the broad
pattern is that later iterations are recovering from P1's initial drop rather
than surpassing the fixed baseline. Further iterations of this same guarded
100-root, cheap first-only continuation setup are unlikely to provide a large
improvement without changing the objective or menu/leaf model.
