# 18-claim: fixed regret learning-rate schedules on O's recipe

**Status: complete (6 October 2026).** Both arms reached 17,500 iterations. [Results](#results-complete-6-october-2026). This is the direct average-policy test motivated by the [regret-fit probe](2026-10-05_11-20-00_18_claim_regret_fit_probe.md) and the [C continuation forks](2026-10-05_14-00-00_18_claim_c_continuation_low_regret_lr.md). The latter improved the current policy at a low rate but worsened its average, so one-step fit metrics cannot decide the schedule.

## Question and design

Can a rate that decays **from the start** improve O4 average-policy exploitability, especially the player-2 contribution, relative to the saved constant-rate O run?

| Arm | Regret fit rate at iteration `t` | Rate at 17,500 |
| --- | --- | ---: |
| O control | Constant `1e-3`; saved run, stopped at 17,500 | `1e-3` |
| O sqrt | `1e-3 × min(1, sqrt(1000/t))` | `2.39e-4` |
| O inverse | `max(1e-4, 1e-3 × min(1, 1000/t))` | `1e-4` |

The two new arms start from scratch, seed 17, and stop at iteration 17,500 to match O. All use O's call averaging, cumulative conditional regret targets, 512×512 regret networks, 24 regret steps, batch 1,024, the same K ramp **over 20,000 iterations**, 8M strategy reservoirs per player, six online strategy steps, and O4 refits. Only the regret learning rate differs; the strategy optimizer stays at `1e-3`, and Adam state is not reset.

Every 500 iterations, save current, online-average, and O4-average policies and evaluate their **exact** exploitability by seat on CPU. Compare full curves and the last five O4 points at matched iteration and cumulative roots, not a single best snapshot. A lower current-policy value without a persistent lower average-policy value is not success. There is no early stopping at 10,000 because the question is late behavior. One seed cannot resolve small differences; a clear positive result should be repeated.

The existing O control reached O4 exploitability **0.002008** at 17,500. The dashboard reads its saved evaluations through a read-only symlink, without rerunning O.

## Run

The VM run is `/root/liars_poker/artifacts/cfr_plus_18_regret_schedules/main_20261005`, launched in tmux session `regret_schedule_18` while P continues. The dashboard is on VM port 8777, forwarded to `http://127.0.0.1:18777/` by `scripts/tunnel_vm_dashboards.ps1` after restarting that tunnel.

Each arm keeps one atomic rolling checkpoint, rewritten every 500 iterations. Large checkpoint writes and O4 fits share P's locks; frozen O4 inputs live in `/dev/shm`. At launch the VM had about 14 GiB free disk and 112 GiB available RAM. Tiny GPU smoke runs of both modes completed, including O4 snapshots. The schedule arms started and P continued training.

To resume after a VM restart, from the VM repo run `bash scripts/start_cfr_plus_18_regret_schedules.sh /root/liars_poker/artifacts/cfr_plus_18_regret_schedules/main_20261005`.

## Results (complete, 6 October 2026)

O4 exploitability (exact, ×10⁻³), with [player-2 strategy / player-1 strategy]. Data: [`cfr_plus_18_regret_schedules_20261005`](../../data/cfr_plus_18_regret_schedules_20261005).

| Iteration | O (constant `1e-3`) | O_sqrt | O_inverse |
| ---: | --- | --- | --- |
| 2,000 | 6.45 | 6.19 | 5.93 |
| 7,500 | 2.30 [0.96/1.34] | 1.76 [0.74/1.02] | 1.69 [0.73/0.96] |
| 10,000 | 2.26 | 1.43 | 1.29 [0.55/0.74] |
| 15,000 | 2.11 [1.18/0.94] | 1.17 | 1.08 [0.50/0.58] |
| 17,500 | 2.01 [1.09/0.91] | 1.18 [0.60/0.57] | 0.94 [0.40/0.54] |
| Best | 2.00 (16k) | 1.15 (15.5k) | **0.88 (17k)** |

The ratio to O, as a geometric mean over each window:

| Iterations | 2–4k | 4.5–7.5k | 8–10k | 10.5–12.5k | 13–15k | 15.5–17.5k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| O_sqrt ÷ O | 0.93 | 0.83 | 0.66 | 0.62 | 0.57 | 0.58 |
| **O_inverse ÷ O** | 0.91 | 0.77 | 0.60 | 0.55 | 0.48 | **0.45** |

- **A clear, persistent improvement in the average policy, not just the current policy.** O_inverse is 0.45× O late. Both players improve, player 2 most (0.42 against 1.11 over the last five snapshots), and **there is no late rise**. The current policy also improves: median of the last five 12.4 × 10⁻³, against 20.1 for O.
- **The 1/t decay beats t^−½,** by about 0.8× late.
- **O_inverse's best (0.000881 at 17,000) is the best fully neural policy so far.** It was re-evaluated exactly from the saved file, and is now at `artifacts/cfr_plus_18_regret_schedules/r4_s4_h2_hp2pt_ss___20261005-173319/O_inverse/17000/average_policy` locally. By samples it matches `exact4096`'s table (0.0010 against 0.0011 at 100M roots per player).
- **But it flattens after about 15,500 iterations** (0.94, 0.94, 0.88, 0.94). Against samples, its slope falls from −0.53 (10–40M roots) to −0.34 (40–130M), while the best table run keeps −0.58. By 130M it is 1.5× ramp8m.
  - **The likely cause is the floor:** the learning rate reaches `1e-4` at iteration 10,000, and stays there while each update keeps shrinking.
  - **Next:** a lower floor (for example `2e-5`), or the adaptive controller ([proposal](2026-10-05_16-00-00_18_claim_regret_lr_schedule_and_adaptive_control.md)), which would keep reducing the step as long as the fit overshoots.
- **This reconciles with the [C forks](2026-10-05_14-00-00_18_claim_c_continuation_low_regret_lr.md).** A sudden drop at 20,000 disturbed the average. A smooth decay from the start does not.
- **One seed.** The runs match O exactly until iteration 1,000, so differences come from the schedule rather than different random draws, but the size of the late gain still needs a repeat.
