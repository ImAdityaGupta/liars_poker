# 69 claims: self-generative opening meta-iteration

**Run began:** 20 October 2026. **Compute:** Vast `55757575`, RTX 5090. Work and primary artifacts stay on the 5090; completed results are mirrored under local `artifacts/cfr69_meta_20261020/`. The VM remains running.

## Method

P1 selects only the first claim by hand and follows the pinned D8M 42,752-iteration blueprint thereafter. The opponent selects a continuation option at the post-opening infoset. Each tabular solve uses blueprint, J, always-call, and all generated Rᵢ continuation policies. After solving Pᵢ, generate a fresh depth-one responder Rᵢ against Pᵢ's opening distribution, evaluate Pᵢ against that response, and add Rᵢ to the menu for the next solve. Root belief calculations use Pᵢ's hand-specific opening probabilities; rollouts after the forced opening use the blueprint continuation.

Each responder value column samples eight continuations for every one of the 69 openings and 14,160 legal ordered hand pairs. The depth-one responder is belief-aware and replans through the full game. Tabular CFR+ uses 2,000 iterations per solve. The fixed blueprint, J, and always-call columns are shared across meta iterations.

## Initial results

The blueprint's own depth-one responder R₀ scores a 54.25% seat-2 win rate, corresponding to **4.25 percentage points of one-sided depth-one discovered exploitability** (replicate-based 95% interval 4.20–4.30 points). This is the eight-replicate value-table estimate, not exact full-game exploitability.

Solving the four-option menu `{blueprint, J, always-call, R₀}` for 2,000 iterations took 133.4 seconds. The resulting P₁ opening policy has weighted total variation 0.481 from the blueprint and predicted value −0.0280 against that menu. A fresh responder R₁ found a much stronger response: P₂ wins **61.48%**, or **11.48 points of one-sided depth-one discovered exploitability** (95% interval 11.35–11.60). This is worse than the blueprint baseline and shows the initial continuation menu did not cover the vulnerability introduced by P₁.

R₁'s full table took 342.3 seconds for 7,816,320 rollouts. It passed validation with maximum raw-mean error `1.19e-7`. The five-option solve `{blueprint, J, always-call, R₀, R₁}` took 128.1 seconds for 2,000 iterations and produced P₂ with weighted total variation 0.377 from blueprint and predicted menu value −0.0577. The grouped R₂ table against P₂ is now running on the 5090.

The reported discovered-exploitability intervals reflect variation across the eight rollout replicates. They do not include error from using a depth-one responder, fitting or abstraction error, or the possibility of a stronger opponent strategy.

## Artifacts and code

Remote run root: `/root/liars_poker/artifacts/cfr69_meta_20261020/`. Local mirror currently includes P₁ and the complete R₁ table in `artifacts/cfr69_meta_20261020/`; the archive hash is `3df80e025b17115cb12eb806b3ef5cc0c0169172ec13e80781a3f6235dda7944`.

Implementation: `scripts/solve_cfr69_meta_iteration.py`, `scripts/collect_cfr69_opening_table_batched.py`, `scripts/run_cfr69_meta_responder_table.sh`, and `scripts/evaluate_cfr69_meta_d1_table.py`. The responder uses a hand-specific opening-probability override when constructing Pᵢ's posterior, while retaining the blueprint for later P1 actions.

## Unattended 8-hour continuation

At 01:14 UTC on 20 October, the completed R₂ table validated and P₂ scored against its own fresh depth-one responder at **57.34% P2 wins**, or **7.34 points of one-sided discovered exploitability** (eight-replicate 95% interval 7.29–7.40 points). This is above the blueprint's 4.25-point baseline, so the meta process is still exploratory and has not yet demonstrated an improvement.

An unattended supervisor is now running in tmux session `cfr69_meta_overnight` on VM `55757575` (RTX 5090), with an eight-hour deadline of **09:14 UTC, 20 October 2026**. It repeats: solve the next opening policy using all current continuation columns, generate and validate its full Rᵢ depth-one response table, then score that policy against the fresh responder. Each solve uses 2,000 CFR+ iterations; each new table uses 8 rollout replicates and responder history batches of 32. It finishes the current cycle before exiting if a stage crosses the deadline. The VM is left running.

Live durable logs are on the VM under `/root/liars_poker/artifacts/cfr69_meta_20261020/`: `unattended_8h.log` (full stage output), `unattended_progress.jsonl` (timestamped events and results), `unattended_latest_status.json` (current stage and last score), and `unattended_manifest.json` (run settings/deadline). Ask for status at any point; the supervisor does not need chat interaction. Its code is `scripts/run_cfr69_meta_unattended.py` with launcher `scripts/start_cfr69_meta_unattended.sh`.

## Live dashboard

A separate read-only observer now serves the run at **http://127.0.0.1:18784/** through an SSH tunnel. It refreshes every 10 seconds and shows the active stage, deadline countdown, fresh-responder scores with replicate intervals, and recent events. It runs in its own `cfr69_meta_dashboard` tmux session and reads only the experiment's JSON logs. The local tunnel is started by `scripts/tunnel_cfr69_meta_dashboard.ps1`; dashboard code is `scripts/monitor_cfr69_meta_run.py`. Adding the dashboard did not pause or modify the meta-run process.
