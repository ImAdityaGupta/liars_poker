# Six-rank Showdown 2v2: one-million-edge continuation

## Decision

Continue the saved 2,000-update neural CFR+ policy at **1,000,000 intended sampled claim edges per update**. Publish O4 and evaluate both seats against fresh sampled depth-one responders every **500 updates**: 2,500, 3,000, 3,500, and 4,000. This is approximately 500 million intended edges between evaluations. Each publication uses 1,048,576 games per seat. There is one training lineage and no recipe comparison branch.

## Starting point and implementation

The source run is `artifacts/showdown_rank6_2v2_20261027` on VM 58022207. It ended at update 2,000 with 400,000,000 intended and 395,580,818 actual sampled edges. Its five O4 evaluations at updates 250, 500, 1,000, 1,500, and 2,000 remain available. At update 2,000 the sampled depth-one discovered gap was 0.0196293 (P1 target win rate 0.4943805; P2 target win rate 0.4859902).

The trainer rejects changing `edge_target` within an existing run directory. Its supported checkpoint fork preserves the policy networks, optimizer/trainer state, replay, Q model, RNG, and root controller; it changes only the edge target and the derived Q fit cadence. The continuation is `artifacts/showdown_rank6_2v2_1m_20261028`, with config `configs/neural_cfr_plus/showdown_rank6_2v2_1m.json`. All other recipe settings stay the same: 24 regret fit and 6 average fit steps per update, fixed regret learning rate 0.001, unit regret-record weights, 512-root traversal batches, and O4 5,000 fit steps per seat.

`scripts/run_showdown_publication_loop.py` serializes training, O4 publication, and scoring on the single GPU. The continuation was launched in tmux session `showdown_r6_2v2_1m` using `scripts/start_showdown_rank6_2v2_1m.sh`. The dashboard at [localhost:18804](http://localhost:18804) combines the previous scores with new publications; the read-only monitor and trainer are separate sessions.

## Initial checks and result status

The new run loaded its source checkpoint and reached update 2,115 while the dashboard was checked. The controller target is 1,000,000; at update 2,050, it sampled 994,660 edges, with 10.48 GiB peak GPU allocation and no controller limits reported. This verifies that the larger update is being delivered, rather than merely increasing the configured target. No new O4 evaluation has finished yet; the first is scheduled for update 2,500.

The dashboard backend merge and frontend axis rendering passed local checks (`tests/test_showdown_monitor.py`, `scripts/check_showdown_dashboard_axes.js`), and the live `/data` response showed all five old evaluations, a 4,000-update target, and the continuation's current iteration.

## Interpretation boundary

The displayed gap is a sampled depth-one diagnostic against each policy's own responder. Its confidence interval measures Monte Carlo uncertainty, not uncertainty about whether a stronger opponent exists. Comparison at new publication points should use cumulative **actual sampled edges** alongside update count, since the controller can deviate slightly from intended edges.
