# PBS18: oracle versus learned continuation values

## Question

The user asked whether remaining exploitability reflects inadequate value
learning, and whether replacing the network with an oracle can test this.
Round16's repeated depth-two neural policy has a32-seed full-BR gap2.323379%.

An oracle query accepts the same latest claim, actor and hand likelihood
factors as the network. It solves that continuation to terminal outcomes with
tabular CFR+, returning per-hand best-response values against the converged
opponent strategies. Zero-own-reach hands still receive meaningful values.
This is a numerical oracle, not a symbolic exact solution: each query must
meet a measured local full-BR gap of0.02 percentage points, retrying from256
up to16,384 updates. That gap is not a uniform per-hand value-error certificate.

## Stage 1: value error and cost

1. Reuse all saved labels from the earlier256-update matched-oracle opening
   diagnostic (34,816 queried PBSs). Score networks from rounds00,05 and16 on
   exactly the same labels. No new fitting.
2. Run a256-update depth-two opening search with the round16 network. Save its
   actual leaf beliefs after updates8,32,64,128,256. Solve these680 queries to
   terminal outcomes, and score all three networks on these common inputs.
3. Record conditional posterior-weighted RMSE, all-hand RMSE, maximum error,
   oracle convergence checks and wall time. Utilities are signed[-1,+1]; these
   RMSEs are not percentage exploitability gaps.

The old labels sample oracle-induced beliefs; the fresh labels sample current
network-induced beliefs. Both matter because changing the value provider changes
the beliefs searched. Neither dataset covers every later deployment boundary.

## Stage 2: controlled opening-policy comparison

The existing oracle run used256 opening CFR+ updates, accurate matched terminal
continuations, and exact own-reach integration of all256 complete policies.
Its independently verified gap is1.560928%.

Run the same construction with round16 network values driving the opening
search. After each opening iterate, solve and attach accurate terminal
continuations for that iterate's ranges, exactly as in the existing oracle run.
The only intended change between arms is the value provider during opening
search. Reuse the existing oracle control; do not rebuild it.

This isolates the effect of learned leaf values on the first block. It is
deliberately different from the repeated neural-block policy scored at2.323379%:
both comparison arms use terminal-solved suffixes. It cannot alone determine
the additional error from repeatedly resolving later blocks. Replacing every
network query throughout full32-seed policy construction would require many
more oracle solves and is not launched without a credible timing estimate.

Use checkpoints8,32,64,128,256 and an independent CPU/FP64 full-BR verification
of the final integrated policy. Store current network-query labels for reuse.

## Implementation and status

- Research VM58333403; separate5v5 untouched.
- Probe: `scripts/probe_pbs18_round16_oracle.py`.
- Probe log: `artifacts/pbs18_20261104/oracle_probe.log`.
- Probe outputs: `artifacts/pbs18_20261104/oracle_network_probe/`.
- Controlled driver: `scripts/run_pbs18_depth2_oracle_benchmark.py`,
  `--search-values network`, round16 model, separate output directory.
- Same tested oracle, exact calls, regret/averaging rules and terminal kernels
  as the original oracle experiment. No new training or CFR-AVG changes.

Stage1 completed:680 fresh queries in21.25sec, with all accepted local gaps
below0.02pp. Round16 weighted RMSE0.06523 on saved oracle queries;0.05391..0.07491
across the five fresh-query batches. Three oracle correctness tests passed.
Stage2 completed in18.82min, followed by independent CPU verification.
Launcher: `scripts/start_pbs18_network_oracle_tail.sh`.
Log: `artifacts/pbs18_20261104/network_oracle_tail.log`.
Outputs: `artifacts/pbs18_20261104/network_opening_oracle_tail/`.
Final independent verification and report generation run automatically.

## Results

Completed and independently verified. At256 opening updates, the network arm
has gap1.56962783% versus oracle1.56092784%, a difference of0.00870 percentage
points. Both use accurate terminal tails and exact complete-policy averaging.
This is not an improvement of the deployed repeated-neural policy, whose32-seed
round16 gap remains2.32337905%. The result supports the adequacy of the learned
values for this opening test; it does not certify their accuracy at later
repeated-search beliefs. It also cannot isolate later value error from finite
search or finite-seed integration effects. Larger networks or lower generic
RMSE are therefore not established as the primary next bottleneck.

![Controlled comparison](../../figures/pbs18_oracle_network_20261104.png)

Both arms average complete opening-plus-terminal strategies over all opening iterates; no finite-seed mixture is used here.

| Opening updates | Oracle leaf gap | Network leaf gap | Network-arm elapsed min |
|---:|---:|---:|---:|
| 8 | 12.585634% | 14.267985% | 0.47 |
| 32 | 4.990739% | 5.197609% | 2.08 |
| 64 | 3.429657% | 3.730910% | 4.33 |
| 128 | 2.368381% | 2.287022% | 8.95 |
| 256 | 1.560928% | 1.569629% | 18.82 |

Final network arm independently verified: gap **1.569628%**, P1 win 52.813715%, P2 win 45.616658%.

### Prediction error on the saved oracle-query dataset

| Network round | PBS rows | Posterior-weighted RMSE | All-hand RMSE | Maximum absolute error |
|---:|---:|---:|---:|---:|
| 0 | 34816 | 0.07594 | 0.10414 | 1.74728 |
| 5 | 34816 | 0.06671 | 0.08529 | 2.39692 |
| 16 | 34816 | 0.06523 | 0.09704 | 2.11383 |

Errors use signed utility units, not percentage exploitability. Maximum errors can be on zero- or low-probability hands; this table does not assign their causal importance.

[Raw data, including fresh round16-query errors](../../data/pbs18_oracle_network_20261104.json).

## Stage 3: connect the actual agent to the oracle diagnostic

The actual agent and the terminal-tail diagnostic **can be compared**. Their
score difference is useful evidence; however, changing both the continuation
and the number of integrated opening iterates prevents assigning the whole
difference to the continuation alone.

To bridge them, reconstruct the actual agent's same32 sampled opening
strategies (same seeds, batched solve and256 updates), then replace only their
later repeated neural blocks with accurate terminal-solved continuations.
Integrate these32 complete policies using the same own-reach weighting.
Check that the resulting opening probabilities match the saved actual policy,
then independently verify the whole-game full-BR score with CPU/FP64.

This measures the effect of replacing the continuation system as a whole.
It does not separate later neural approximation, shallow search convergence,
and repeated handoffs. The separate all256-iterate terminal-tail result then
shows the effect of opening integration for this diagnostic.

Driver: `scripts/compare_pbs18_paired_tail.py`.
Outputs: `artifacts/pbs18_20261104/paired32_terminal_tail/` on VM58333403.
Completed in169sec including independent CPU/FP64 verification. Opening
probabilities matched the saved actual agent exactly (maximum difference0).
All accepted terminal solves had local gap <=0.019841 percentage points.

| Policy construction | Full-BR gap |
|---|---:|
| Actual round16 agent:32 seeds, repeated neural blocks | 2.323379% |
| Same32 opening strategies, accurate terminal tails | 2.241872% |
| All256 network-driven opening iterates, accurate terminal tails | 1.569628% |
| All256 oracle-driven opening iterates, accurate terminal tails | 1.560928% |

Replacing later play while holding the opening mixture fixed improves the
gap by0.081507 percentage points. Integrating all256 opening iterates with
terminal tails improves it by another0.672244 points. Thus most of the
original0.753751-point discrepancy is explained by finite opening-policy
integration in this comparison, not by the later continuation replacement.

This is a diagnostic decomposition, not an assertion that these effects add
independently for arbitrary policies. The complete32-seed policies have exact
full-BR evaluations: the finite-seed issue changes the constructed policy,
not the accuracy of evaluating its outcomes. More seeds for the actual agent
may help, but this test does not establish that its full mixture would reach
1.57%, nor does it establish that every later neural value is accurate.

The paired terminal-tail policy scores P1 win52.076623% and P2 win45.681505%
against their respective full best responses. No additional training or
30-claim run was launched; the research GPU is idle after completion.

[Paired comparison evidence](../../data/pbs18_paired_tail_20261104.json).
