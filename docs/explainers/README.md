# Explainers

Background notes, specifications and proposals for the neural CFR+ work. For experiment reports and current conclusions, see the [experiment index](../experiments/README.md); for a front page linking everything, see the [docs README](../README.md). **30-claim scaling entries updated 11 October 2026.**

Each entry gives the note's purpose and how current it is. Notes written before a result came in are marked where a later experiment changed the picture.

## Start here

[Six-rank 5v5: the research journey](showdown_rank6_5v5_research_journey.md) — **29 November retrospective**, from hybrid CFR+ through belief search, analytic leaves, learned continuation games and larger trees; four graphs, current reference policies and limits of the evidence.

[Inside the value network: inputs, swapping and CALL baselines](value_network_inputs_and_call_baseline.html): interactive seat/role mapping, all 2,092 input features, blocker-corrected immediate CALL values, future calling-range selection, residual output heads, and proposed better baselines. Works offline; examples are illustrative (9 November).

[Four-ply openings, beliefs and CFR-AVG](four_ply_beliefs_and_cfr_avg.html): interactive P2 belief updates, streamed iterates, average-belief search, and the distinction between deeper search and extra query training. Includes the proposed next 5v5 run; works offline (9 November).

[Training on search queries: visual walkthrough](search_query_training_walkthrough.html): six steps showing how a hypothetical leaf becomes the root of an extra solve, with illustrative claims, hand ranges and training labels (8 November).

[ReBeL and our Bluff Poker implementation](rebel_and_bluff_poker.md): interactive architecture map, oracle results, block handoffs and the remaining scaling work (4 November).

| Note | What it covers | Currency |
| --- | --- | --- |
| [Showdown, six ranks](showdown_rank6_progress.md) | Simple coverage and seat-specific score tracker for all 16 ordered hand-size allocations. | 27 October; 4v4 trained, 15 allocations untrained. |
| [Asymmetric hand sizes](asymmetric_hand_sizes.md) | Ordered allocations, compatibility, neural/O4 launcher, batched sampled evaluation, resume, monitoring and deferred paths. | 27 October; CPU-tested integration, CUDA hardware smoke still required. |
| [Brown continuation adjustment for 69 claims](69_claim_brown_continuation_adjustment.md) | Two-hand worked example, reference ranges, payoff signs, root-gadget distinction, and a proposed V-series test. | 26 October; explanation and proposal, no V run launched. |
| [69-claim neural CFR+ recipe and lessons](69_claim_neural_cfr_plus_recipe_and_lessons.md) | Tested large-run lineage, the best late reference recipe, negative results, and what remains uncertain. | Retrospective through 22 October; depth-one scores are not exact exploitability. |
| [69-claim overnight plateau review](69_claim_overnight_plateau_review_20261018.md) | Paired results through about 82B edges, the higher-LR regression, wider-tree and fitting comparisons, and lessons from 18/30 claims for the next diagnostic. | 18 October; analysis only, running recipes unchanged. |
| [69-claim plateau diagnosis and next tests](69_claim_plateau_diagnosis_and_next_tests.md) | What the late 2M/4M/8M forks establish, corrections to fitting-coverage and loss interpretation, and a focused plan to separate average history, optimization and target noise. | Historical 17 October plan; several follow-ups are assessed in the overnight review above. |
| [Best policies by spec](best_policies_by_spec.md) | **Master index:** for every spec with exact exploitability, the best tabular and best neural policy, with paths, exploitability and the method that made them. Also an 18-claim detail table and how each method works. | **Current (5 October).** Update when the 18-claim runs finish. |
| [What moved the neural recipe, and a 30-claim plan](neural_recipe_lessons_and_30_claim_plan.md) | The 5 October 18-claim results: decaying regret learning rate, exact call averaging and rebalanced player roots. What each fixed, especially player 2's late rise. The resulting recipe, and how to carry each lesson to 30 claims (adaptive step size, call-averaging cost, packed reservoirs). | **Current (5 October, evening);** schedule arms and P still running. |
| [From exact CFR+ to neural CFR+](neural_cfr_plus_from_exact.md) | What the neural trainer replaces in tabular CFR+ (sampled targets, regret network, average network) and how each replacement can stop helping. | Background; still accurate. |
| [Neural CFR+ code map](neural_cfr_plus_code_map.md) | Reading guide to one `run_iteration()` call through the trainer, traversal and target code. | Describes the code after commit `a66eefc`. |
| [Exact reference comparison](claim_exact_reference_comparison.md) | Exact full-tree CFR+ against sampled tables with an exact average, neural regrets with O4 refits, and the online-average run, by iteration. Also how to read `p_first` and `p_second`. | **Current (2 October).** Sampled tables beat exact CFR+ early (about 2×) but flatten later; neural regrets with O4 are about 2× worse than the table. |
| [30-claim recursive-Q work comparison](30_claim_recursive_q_work_comparison.md) | Log-log depth-two score versus cumulative roots and traverser claim edges, including the limited historical full-expansion comparison. | Current through the 720-minute decision-aware fork; full-run edge totals were not logged. |
| [Preparing the first 30-claim run](30_claim_first_run_setup.md) | Why the smoke checks, hardware limits, resume changes, and approximate evaluation led to the final launch configuration. | Setup rationale; see the linked experiment record for live results. |
| [The two long 30-claim neural CFR+ runs](two_30_claim_neural_cfr_plus_runs.md) | Exact setup of the RTX 4060 Ti width comparison and RTX 5090 run/forks, including root counts, fitting, evaluation and comparison limits. | Current through the 7 October archive. |

## Reach, units and regret targets

| Note | What it covers | Currency |
| --- | --- | --- |
| [From exact CFR+ to sampled regret updates](neural_cfr_plus_regret_units_and_bridge.md) | The tabular bridge: how reach `q` and conditional advantage `g` are estimated when sampling, with regrets and average kept exact. | Background for the [tabular bridge](../experiments/18_claim/2026-09-29_01-42-50_18_claim_tabular_bridge.md). |
| [Where reach goes in exact, sampled and neural CFR+](cfr_plus_reach_sampling_and_neural_targets.md) | Why a sampled table keeps reach weighting through visits, while a neural target fitted on visits does not scale its increment by reach. | Background; the experiments since found that adding `N/K` or `N` multipliers to neural targets hurts. |
| [Clip on read](clip_on_read_regret_targets.md) | Specification for fitting signed regret targets and clipping on read. | Implemented. Its status line is out of date: the 18-claim result is in, and clip on read was worse ([results](../experiments/18_claim/2026-09-30_10-37-00_18_claim_clip_on_read_and_aggregation_mse.md)). |
| [Predictive regret matching (PRM+, PCFR+)](predictive_regret_matching.md) | The predictive step in VR-DeepPDCFR+ and PCFR+: how it works, why it is fast, why it needs the "post" alternation order (which `CFRPlusDense` does not use), why noisy sampled regrets erase most of its gain, and why it did not beat CFR+ on exact 12-claim Liar's Poker even without noise. | Explainer with toy and exact 6- and 12-claim checks (11 October). Recommends parking it; not implemented in the trainers. |
| [Aggregate-then-clip, clip on read and the hybrid](aggregation_and_clip_on_read.md) | Worked examples of the three target constructions and when each should win. | **Partly superseded.** It argued the hybrid should combine both strengths; at 18 claims the hybrid was 1.3–1.7× worse than aggregate-then-clip ([results](../experiments/18_claim/2026-09-30_10-37-00_18_claim_clip_on_read_and_aggregation_mse.md)). The single-visit argument for larger games is untested. |

## Why training stalls, and how to train at scale

| Note | What it covers | Currency |
| --- | --- | --- |
| [69 claims after unit regret weights: the recipe space](69_claim_unit_weight_recipe_space.md) | Results of the unit-weight Stage A and overnight arms; what unit weights overturned; where iteration time goes; what the regret-fit logs show (fits close only 4–24% of their gap); how to split the recipe space (edges, fit effort, expansion, Q guidance); Q-guided slots, partial weights and a proposed run sequence. Written to discuss with Codex. | **Current (15 October, 14:19 UTC).** Proposal; nothing launched. |
| [Training work: roots, edges, updates, fitting and averaging](training_work_units_roots_edges_updates_and_fitting.md) | Natural work units and the allocation tradeoffs, with measured examples from 18-, 30- and 69-claim runs; distinguishes observed progress from hypotheses about eventual floors. | 14 October 2026. |
| [Batches, microbatches, roots and training steps](batches_microbatches_roots_and_training_steps.md) | Which quantities count starting games, replay rows, optimizer updates, Q collection and evaluation work; worked examples using the current allocation screen. | 14 October 2026. |
| [Why more compute stops helping](why_more_compute_does_not_help.md) | Hypothesis (28 September) for why exploitability falls, levels out and rises with more iterations. | **Largely superseded.** Most of the plateau turned out to be the online average network, about 5× worse than the exact average ([offline average fitting](../experiments/18_claim/2026-09-30_21-47-00_18_claim_offline_average_fitting.md)), plus a regret-network cost of about 2× ([neural O4 run](../experiments/18_claim/2026-10-01_07-56-40_18_claim_neural_o4_refit_cpu.md)). |
| [GPU training schedules](gpu_training_schedules.md) | Open questions about fitting steps, learning rate, batch size and averaging on the GPU, with proposed diagnostics. | Plan from 30 September. The averaging questions are answered by Part A of the [schedule experiment](../experiments/18_claim/2026-10-01_10-25-57_18_claim_average_fit_traversal_schedule_regret_noise.md) (use O4); the regret-fit questions remain open (Part C). |
| [Partial action expansion and VR-MCCFR](partial_action_expansion_and_vr_mccfr.md) | Plain-language example of unbiased top-action-plus-remainder opponent sampling, our existing own-action sampling, and how learned action-value baselines reduce noise. | Explainer; the linked 18-claim experiment has since run. |
| [Testing action expansion at 30 claims](30_claim_action_expansion_test_plan.md) | Original staged own-action and opponent-action expansion design. | Historical plan; recursive Q, risk allocation and opponent branching have since been tested (see the [experiment index](../experiments/README.md)). |
| [Learned history baselines](learned_history_baselines.md) | The baseline idea from VR-MCCFR, DREAM and VR-DeepDCFR+: estimate untaken actions' values with low variance. | Background; recursive opponent-node correction has now been implemented and tested at 30 claims. |
| [Recursive baselines, stronger best responses, and re-solving](next_steps_recursive_baselines_best_response_and_resolving.md) | Implemented recursive-Q evidence and still-open variance diagnostics; stronger evaluation and guarded play-time search plans. | Section 1 updated 11 October; sections 2–3 remain plans. |
| [Neural CFR+ refactor plan](neural_cfr_plus_refactor_plan.md) | What the small refactor did, which paper features the code must accommodate, and a staged plan. | Plan; the structural refactor is deliberately delayed until a feature needs it. |

## Playing strength

| Note | What it covers | Currency |
| --- | --- | --- |
| [Which starting hands are good (18 claims)](starting_hand_values_18_claim.md) | Exact P(win) for each of the 10 hands as opener and as responder, from ramp8m and O_inverse_P playing themselves; why the opener's 53.7% edge comes from unpaired hands; the hand-against-hand matrix; and the method, with per-hand best-response checks. | **Current (9 October).** |
| [Search at play time](search_at_play_time.md) | Improving a trained policy at decision time: beliefs, why best-responding to your own model is the wrong way to play, safe subgame re-solving (DeepStack, Libratus, ReBeL), why Liar's Poker suits it, and how a search player would be evaluated. | Explainer (5 October); nothing implemented. |

## Evaluation beyond exact

| Note | What it covers | Currency |
| --- | --- | --- |
| [Why the 30-claim BR confidence intervals are wide](30_claim_br_confidence_intervals.md) | The weighted sweep as the sample unit, the two-seat 95% calculation, a real 960-minute numerical example, pairing, and what the interval cannot say about true exploitability. | Current (7 October 2026). |
| [Best responses without exact evaluation](non_exact_best_response_methods.md) | Approximate best-response families (LBR, depth-limited search, MCTS, learned responders) and how to calibrate them at 18 claims before 30. | Proposal (1 October); nothing implemented. |
| [Making the best response better](better_best_responses.md) | What our depth-limited, exact-belief responder does now, the 12× batched/GPU speed-up, where it can still fall short (the leaf rule above all), and the order in which to strengthen it. | Explainer and plan (5 October). |
