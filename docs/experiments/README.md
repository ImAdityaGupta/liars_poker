# Experiment index (September–December 2026)

**2 December: [S6 versus G50/G100](showdown_rank6/2026-12-02_02-50-00_six_ply_vs_g50_g100.md).** Old GPU restarted for S6-2580/G50 and G100; newer GPU queues S6-4685/G50 after its direct duel. Exact-prefix scoring, 32 then128 residual paths/seat, saved policies and cached handoffs. Both stop after verified compact result backups. [Dashboard18115](http://localhost:18115).

**2 December: [S6-2580 versus S6-4685](showdown_rank6/2026-12-02_01-35-00_six_ply_2580_vs_4685.md).** Direct saved-average comparison queued on the newer GPU,32 then128 residual paths per seat. No opening reconstruction. G0 top-ups complete:50.289% versus50.286% balanced, with overlapping narrow intervals. Both original checkpoints retained.

**1 December: [Six-ply spikes and policy anatomy](showdown_rank6/2026-12-01_00-20-00_six_ply_spikes_and_policy_anatomy.md).** Ten current-iterate spikes, now about 197 updates apart: High 1–5 revive across nearly all hands, with take-off ×1.5 per update. An alternating P2 zigzag in the starved High 1–4 branches precedes each one. Hypothesis: reach-starved CFR+ branches. Policy: 90% pair openings; one card of a rank doesn't raise naming it; P2 calls almost only with zero of the claimed rank. 16 figures.

**29 November: [Uniform six-ply engineering](showdown_rank6/2026-11-29_04-20-00_uniform_six_ply_engineering.md).** Built and running on one 5090: uniform six ply plus 10M selected edges. Full 164.6M-edge solve, restart and both-seat handoffs passed. Streamed CFR+, scaled 12-bit storage, compact replay checkpoints and cached played averages; roughly 60–63s per expanded update in the stress test. Production uses 16 growth stages then 8,192 final updates, a multi-day target. No strength result yet. [Dashboard 18114](http://localhost:18114).

**29 November: [Opening action diagnostic and reference preservation](showdown_rank6/2026-11-29_01-00-00_opening_actions_and_reference_preservation.md).** Exact compatible-hand integration for twelve forced openings against common G50: saved-prefix evaluation takes 23s / 15s, but unresolved suffix mass prevents a full-game action ranking. Preserving G50 and 2x2_50 with matrices, source and scores (6.747 GiB); no resumable training buffers or deletions. Also added the [5v5 retrospective with graphs](../explainers/showdown_rank6_5v5_research_journey.md) and a clearly attributed progress-report update.

**27 November: [Final continuation architecture + large G50 candidate](showdown_rank6/2026-11-27_04-40-00_final_continuation_g50_candidate.md).** Richer leaf game selected provisionally;3.12M-edge/8192-update policy built. Initial16/seat N0/N1/N2 gaps0.557/0.432/-6.068pp, with wide intervals. G50/H152 matches and progressive top-ups running after a reporting repair. Includes fitting comparison, opening behaviour and engineering results. Dashboard18113/games.

**27 November: [Whole-policy continuation games](showdown_rank6/2026-11-26_23-00-00_whole_policy_continuation_games.md#first-production-results--27-november-0400-utc).** Initial stage scored: 2×2 improves real-range prediction on 60/64 claims; own-D1 gap 0.447pp versus single-M 1.228pp, still unresolved at 64/seat. Expanded 512-PBS data collection and later precision top-ups continue. Full results, timings and overnight priorities written up. Dashboard18113/games.

**26 November: [Systematic PBS continuation models and data](showdown_rank6/2026-11-26_18-00-00_systematic_pbs_continuation_architecture.md).** Range-conditioned models, independent solves at several PBSs per history, data-quality and local-decision checks before policy promotion. Live dashboard18113/context. No demonstrated new policy winner yet.

**26 November: [Uniform four-ply M-structure study](showdown_rank6/2026-11-26_15-35-00_uniform_four_ply_m_structure.md).** Dense/low-rank/range-conditioned policies completed64 games per seat on own-D1 and minimum-raise-twice attacks. No demonstrated improvement over original M; fits alone did not predict policy strength. Dashboard18113/mstudy.

**26 November: [All-policy matrix plot](showdown_rank6/2026-11-26_06-00-00_all_frozen_policy_matrix.md).** Thirteen policies, combining the historical eight with C2/C4/G100/G50/G0; H074, H152 and A011 first. PNG/SVG heatmap with numerical 95% CIs, refreshed from complete score blocks. [Current matrix and seat scores](showdown_rank6/2026-11-26_01-00-00_frozen_policy_matchup_matrices.md): six selected pairs continue to128/seat, then G0 head-to-head and own-D1/minimum-raise tests. C2 retained without further games. Dashboard18113.

**25 November: [Gadget regularization and dynamic range-conditioned M](showdown_rank6/2026-11-25_23-35-00_gadget_regularization_and_range_conditioned_m.md).** G50 retains the exact refitted opening/M and changes only later handoffs to a 50/50 gadget/reference-range mixture. CPU/CUDA gates passed; production handoff validation precedes own-D1 and minimum-raise-1/2 scoring through256 per seat/panel. Dashboard18113. Includes the joint expert/gate training proposal for dynamically updated M mixtures.

**25 November: [5v5 opening rules and refit review](showdown_rank6/2026-11-25_22-20-00_opening_rules_and_refit_review.md).** Exact CPU inspection of all246 hands: C4/Large8k open high card69.2%/67.4%, but refit27.2%; high-card rank choices differ dramatically. High-card/pair openings dominate, while multiple sixes consistently favor66. Per-hand examples and graphs; current D1 scores do not establish a unique equilibrium opening rule.

**25 November: [Exact opening integration and precision](showdown_rank6/2026-11-25_19-00-00_exact_opening_precision.md).** Gap-CI formula verified. Six opening integrations take6.4s; integrating a CALL baseline at the unresolved frontier and retaining suffix controls tightens historical8k ordinary-D1 gap half-width0.880→0.513pp using the same saved games. Gains vary for minimum-raise panels. Now deployed for refit ordinary-D1 scoring;19 checks passed. Refit evaluation resumed, precision refreshed at64/128/256 games per seat.

**25 November: [Refitting M and PBS conditioning](showdown_rank6/2026-11-25_16-06-55_refitting_m_from_large_opening_and_pbs_conditioning.md).** Running: 32,768 reused internal teacher PBSs plus 256 additional frontier solves. Separate projected M lowers internal held-out posterior RMSE 0.2745→0.2000 and frontier RMSE 0.2111→0.1879. New 3.12M-edge/4k policy saved; refit-only own-D1 and minimum-raise evaluation resumed through64/128/256 games per seat, with exact-opening precision for ordinary D1. Matched control cancelled. Original M/policies retained; coverage, replay audit, limitations and live figures documented. Dashboard 18113.

**25 November: [Large opening overnight results](showdown_rank6/2026-11-25_07-30-00_large_opening_overnight.md#overnight-review--25-november-1430-utc).** Both 3.12M-edge policies built in31min;2,460 scored trajectories by14:30UTC. Opening CALL/M-game gap falls0.050→0.017pp from4k→8k, but no clear whole-game improvement; minimum-raise attackers still expose weaknesses. Individual CIs, paired comparisons, C2/C4 references and behaviour graphs; scoring continues on18113.

**25 November: [Large-tree solver optimization](showdown_rank6/2026-11-25_05-50-00_large_tree_solver_optimization.md).** About10× faster at1M edges,14.8× at2M;3.12M now fits one5090 at0.163s/update. Full-hand float32 alternating CFR+,22 CPU/CUDA checks, full growth/save/reload and real later-handoff integration.

**25 November: [Minimum-raise prefix attackers](showdown_rank6/2026-11-25_02-00-00_minraise_prefix_attackers.md).** Paused for the larger-opening experiment above. One or two forced minimum raises, then ordinary D1, against frozen C4/C2/C1/C3 in both seats. Completed scores and openings preserved. Integrated hands, rollout controls and played-path coverage; dashboard history retained.

**25 November: [Frontier selection and coverage](18_claim/2026-11-25_01-00-00_frontier_selection_study.md).** Forty exact small-game configurations and 34 expansion probes. Historical selection reach plus a fresh played average avoids major coverage failures; short selection solves and attack-damage signals help in different settings. Three graphs, timings, cold controls and raw results. All finite work complete.

**25 November follow-up: [Cold solve versus continued averaging](18_claim/2026-11-25_00-00-00_persistent_growing_cfr.md#follow-up-cold-512-updates-and-continued-historical-averaging).** Identical 45.7k-edge tree: cold 512 gives 0.022921% exact gap in 2.53s; continued historical average reaches 0.0002326% after 16,384 extra updates, versus 0.0000481% for the fresh average of the same trajectory. Full comparison 94s, graphs and numerical checks recorded. Historical averaging was lagging, not stuck.

**25 November: [Persistent growing-tree CFR+](18_claim/2026-11-25_00-00-00_persistent_growing_cfr.md).** Complete small-game testbed: exact whole-game evaluation in0.12s, resumable growth from5.7k to45.7k edges. Retained regrets/fresh average reach0.002041% exact gap; unchanged small tree remains5.20% at equal compute. Historical-average variant0.3224%; fixed uniform suffix limits transfer claims. Graphs, eight CPU/CUDA checks and float64 verification. C2/adaptive scoring remains paused.

**23 November: [Iterative range-conditioned continuations](showdown_rank6/2026-11-23_14-00-00_iterative_range_continuations.md).** Fresh exact occupancies and mixed regret updates at each independent frontier; fused GPU dynamic programming, suffix compaction, numerical checks, and 128 inner updates. Whole-game own-D1 test queued at 128 trajectories/seat; original learner preserved with automatic resume. Compact-game local residual is reported separately from whole-game exploitability.

**23 November13:30: [Overnight results](showdown_rank6/2026-11-23_05-45-00_range_conditioned_continuation.md#overnight-analysis-23-november-1330-utc).** Range-dependent one-pass continuation failed:17.107pp own-D1 gap. Larger learned-M openings completed512/seat:64k2.637pp,256k1.884pp, with CIs and paired tests.64k beats matched4k;256k-versus64k still uncertain. Learning resumed automatically07:50, completed cycles25-28; latest gap3.407pp, no clear further learning gain. Refreshed opening figure and full timing/fitting analysis.

**23 November: [Range-conditioned continuations](showdown_rank6/2026-11-23_05-45-00_range_conditioned_continuation.md).** Running: separate ranges and M matrices at each frontier, using a cheap backward improvement at frozen reference occupancies. No belief pooling; exact payoff for an approximate compact policy. GPU sweeps, parity checks, full-game smoke; 128/seat own-D1, then larger saved openings to512/seat and automatic learner resume. Live individual scores and CIs in the report/dashboard18813.

**23 November: [Last-claim game plan and results](showdown_rank6/2026-11-23_04-23-29_last_claim_game_plan.md).** Frozen November10 continuation scored42.500% P1/49.841% P2, own-D1 gap7.660pp[5.088,10.232],128/seat. Compact supplied-range optimization responds to beliefs but remains costly per frontier. Follow-up above tests a cheaper range-dependent approximation.

**23 November: [Opening scale and fitting study](showdown_rank6/2026-11-22_22-59-05_opening_scale_and_fitting_idea_study.md#completed-comparisons-23-november).** Complete: projected fitting plus64k opening expansion gives1.273% own-D1 gap versus5.419% for matched existing4k; paired reduction4.146pp[0.540,7.752], exploratory64/seat screen.256k gives2.637%. Uniform four-ply fits (22.55GiB,128-update probe); refreshed graphs and individual CIs. Original indefinite learner resumed, human cycle25. Dashboard18813.

**Precision extension queued after the range study:** saved projected64k/256k policies from256 to512 trajectories per seat, retaining original samples. Projected4k is complete at256/seat; raw4k extension is stopped with its prefix retained. Learning is preserved in memory and resumes automatically afterward. Dashboard18813.

**04:05UTC interim:**64k gap2.821% at256/seat;256k gap0.958% at128/seat, currently extending. Their paired128/seat difference remains uncertain. Larger-budget evaluation continues unchanged; latest completed-panel graph and individual CIs are in the report.

**22 November: [Fitting regression review](showdown_rank6/2026-11-22_20-22-37_coherent_continuation_fitting_review.md).** Five saved models compared on fixed test sets: most apparent regression is changing fresh data. Found a pre-existing raw-versus-clipped payoff fitting mismatch; matched projected fitting improves held-out errors, with playing strength still untested. Production resumed unchanged; dashboard now pairs before/after errors on each fresh set.

**22 November: [Continuation recipe comparisons](showdown_rank6/2026-11-22_12-35-00_coherent_continuation_recipe_screen.md).** Larger early search and payoff smoothing showed no convincing gain in short D1 screens. Indefinite learning resumed from cycle17 with richer teachers and relative-reach target completion; includes GPU memory fixes, sizing and resume checks. Dashboard18813. Seventeen cycles are complete across this report and the [original coherent-game study](showdown_rank6/2026-11-21_13-10-49_sog_small_learning_studies.md), typically around3.2pp own-D1 gap; best point estimate1.97pp needs confirmation.

**21 November: [Cold SoG learning with broader supervision](showdown_rank6/2026-11-21_12-23-23_sog_cold_batched_learning.md).** Paused for the continuation-game studies above. Fresh network; actual intermediate search inputs; distinct-input batching; stronger early teachers; history-grouped validation. Target-quality and GPU sweeps, full learning/evaluation/resume smoke; old dashboard18812 retained.

**21 November: [SoG-inspired growing resolver](showdown_rank6/2026-11-20_23-40-00_sog_growing_resolver.md).** Paused for the cold restart above. Original average-policy resolver, opponent-value handoffs and recursive value learning; numerical checks, GPU sweeps, actual-policy D1 and overnight results. Old artifacts and dashboard18811 retained; no convincing strength improvement established.

**20 November: [GSG handoff repair](showdown_rank6/2026-11-20_04-20-00_gsg_handoff_repair.md).** Paused with completed results preserved. H152 scores49.91% P1/48.99% P2; fresh restricted-attacker scores46.32%/47.86%, with CIs and scope in the report. Includes matched-root diagnostics, numerical/memory repairs and timing evidence.

**20 November: [Affordable attacker study](showdown_rank6/2026-11-20_01-47-00_affordable_attacker_study.md).** Completed; expensive own-D1 remains paused with progress retained. Cheap attacks expose large GSG/HALF0 weaknesses. A011's32-score target-specific confirmation remains unresolved around5.9% restricted gap. Includes hybrid calibration,4.2x query batching, carried-belief validation, and GSG handoff-range/compression diagnostics. Figures and small evidence archive retained.

**19 November: [Own-D1 evaluator preservation and optimization](showdown_rank6/2026-11-19_14-36-00_own_d1_evaluator_optimization.md).** Lossless opening-bank checkpoints; exact full-budget comparisons of row prefetch, solver reuse, concurrent A011 queries and GSG leaf reuse. Repeated-query tests improve about 2x; whole-campaign gain remains to be measured.

**19 November: [Own-D1 search-policy campaign](showdown_rank6/2026-11-19_04-00-00_own_d1_search_policy_campaign.md).** HALF0, GSG and archived A011 against their own attackers: exact current-block iterate moments, weighted hidden past states, variable/odd block boundaries, GPU batch tuning and independent controlled scoring. Separate [research directions after GSG](showdown_rank6/2026-11-19_04-00-01_search_directions_after_gsg.md) ranks the deferred work.

**18 November: [Grow-solve-grow at every block root](showdown_rank6/2026-11-18_16-40-00_grow_solve_grow_all_block_roots.md).** Completed 256 scores: 50.91% balanced wins against hybrid152k; encouraging resistance to frozen D1(N006), but not an own-D1 measurement. Full four-ply base, three growth passes, roughly twice the edges, and whole-block commitment. The 19 November campaign measures own-D1 separately.

**18 November: [D1 behavior and range mismatch](showdown_rank6/2026-11-18_15-00-00_n006_d1_behavior_and_range_mismatch.md).** CPU audit of exact opening distributions and saved handoffs: D1 repeatedly raises against N006's high-card-heavy P1; later CALL values under the carried beliefs can differ greatly from those under actual D1 play. Explains seat asymmetry and the limits of pruning under assumed ranges. No new games or training.

**18 November: [Compact recursive whole-game comparison](showdown_rank6/2026-11-18_13-30-00_compact_recursive_whole_game_comparison.md).** Running: 64 matched trajectories/seat for compact 2/4/6 and 4/6 suffixes; same N006 opening and frozen D1(N006). Reuses historical scores and attacker queries, integrates cards, retains reply controls, and reports individual CIs plus paired changes on dashboard18810.

**18 November: [Compact hands and recursive HALF0 search](showdown_rank6/2026-11-18_11-00-00_compact_recursive_half_search.md).** Completed124 GPU configurations,19 correctness tests and4 whole-game integration checks. 4/8/16/32/64-update selection, compression and batching screens, and 2-to-4-to-6 / 4-to-6 trees. Earlier comparison and precision work paused with progress retained.

**18 November: [Handoff depth and branch selection](showdown_rank6/2026-11-18_04-15-00_handoff_depth_and_branch_selection.md).** Paused for the compact-search work above: identical N006 opening with learned, HALF0 two-ply, and HALF0 four-ply suffixes against frozen D1(N006). Records actual boundary PBSs for deeper-search and branch-selection studies. Precision evaluation preserved and suspended.

**17 November: [Exact opening attacks and bounded research diagnostics](showdown_rank6/2026-11-17_21-40-00_exact_opening_attack_diagnostic.md).** Exact hidden-iterate/hand integration exposes N006's P2 opening weakness; matched HALF0 correction helps P1 but hurts P2. Opening convergence, GPU batch sweeps, pilot variance controls, prefix concentration, a game-specific gap lower bound and a two-head consistency check. Eleven enumeration tests pass; no new long run, D1 precision continues.

**17 November: [N006 D1 precision and research direction](showdown_rank6/2026-11-17_18-10-00_n006_d1_precision_and_research_direction.md).** Running after fit14 evaluation; shared opening saved, scoring prefixes streamed, independent pilot sets separate-seat confirmation budgets targeting about+/-1pp balanced win-rate CI. All18 CPU/CUDA gates pass. Reviews O4, hybrid, continuation and PBS results; ranks adaptive depth and adaptive tabular coverage, with a read-only replay uniqueness audit.

**16 November: [N006 hidden-iteration D1](showdown_rank6/2026-11-16_21-50-00_5v5_n006_hidden_iteration_d1.md).** Queued after the matrix: 16 trajectories/seat, 512 updates, exact fresh-iterate integration and eight sampled past states. Private scoring draws remain hidden. Refresh4 parity and leakage regression checks; CUDA validation precedes scoring. Bounded pilot, then automatic checkpoint resume of dense learning.

**16 November: [Frozen baseline/neural matrix extension](showdown_rank6/2026-11-16_20-45-00_5v5_baseline_neural_matrix_extension.md).** Training paused. CALL-only, current-belief half-mixture without a network, and frozen dense fit6 against hybrid74k/hybrid152k and A011, plus neural versus half-mixture.128 public trajectories/seat, exact hand integration and independent rollout controls; matrix and individual-seat95% CIs update during scoring.

**16 November: [Larger ordinary data with cheaper dense solves](showdown_rank6/2026-11-16_16-30-00_5v5_large_ordinary_dense_data.md).** Round-5 warm branch: 65,536 trajectories/cycle, 32-update local teachers, 2% refined at512; student fits during frozen-teacher collection. Finite 16/32/64/512 comparison and batch sweep; GPU collection/fit/score/resume gates pass. Evaluation stays at512. Indefinite learner and dashboard18810.

**16 November: [Controlled D1 and current-belief half-mixture correction](showdown_rank6/2026-11-16_04-50-00_5v5_current_half_correction_overnight.md).** Bounded independent controlled D1 pilot, then mandatory GPU and resume gates before cold indefinite correction learning. Ordinary current-belief backups replace the failing value-difference shortcut; whole-block sampling/handoff retained. Protected actual-frontier supervision, broad teacher coverage, persistent Adam/replay and controlled seat scores. Paused after completed round5 for the larger-data branch.

**16 November: [Block-aware D1 responder](showdown_rank6/2026-11-16_04-08-00_5v5_block_aware_d1.md).** Exact integration of fresh hidden CFR iterates, sampled prior block states, all legal raises. Six local checks pass, including explicit boundary enumeration; GPU parity and timing follow. Corrected four-ply evaluation completed: P1/P2 wins50.565%/50.594% vs hybrid152k, no clear gain over two-ply middle.

**16 November: [Corrected half-mixture, four-ply middle blocks](showdown_rank6/2026-11-16_02-43-27_5v5_exact_half_four_ply_blocks.md).** GPU B parity checks, batch sweep and full512-update timing precede64-per-seat evaluation against hybrid152k. Four plies throughout nonterminal play; complete tails at<=12 raises. Whole-block sampling and belief handoff retained, no intermediate resolving. No neural training; compact PBS/value diagnostics saved.

**16 November: [Half-mixture solver audit and CALL-teacher supervision](showdown_rank6/2026-11-15_23-21-58_5v5_call_teacher_learning.md).** Complete: exact average/current reweighting replaces the failing modified CFR-AVG shortcut; P1/P2 wins vs hybrid152k rise from49.050%/39.538% to50.674%/50.404%, with95% CIs. Exact restricted-game checks isolate the solver failure.516 teacher targets include99 nonterminal ply4 positions across49 groups; matched fitting remains slightly better with the half baseline. Eight local checks and GPU parity checks pass. Figures, reasoning and compact backups saved; further neural training held for solver review.

**15 November: [Half-mixture overnight review](showdown_rank6/2026-11-15_11-50-00_5v5_half_mixture_overnight_review.md).** Three rounds verified; only R1 scored: P1 48.417%, P2 40.264% vs hybrid152k. Opening-frontier labels remain sparse (264 across three rounds), with weak held-out generalization and key-group scheduling bias. GPU B is stopped at review; recommendations and figures saved locally, no new run launched.

**15 November: [Deeper baseline search and repeated residual learning](showdown_rank6/2026-11-15_04-00-00_5v5_baseline_search_and_residual_learning.md).** Adaptive CALL study complete: P1/P2 wins49.391%/49.387%, no established gain over four-ply CALL. Cold half-mixture correction learner running indefinitely on B after smoke/resume/numerical gates and batch tuning.4096 episodes/round, protected actual-frontier supervision, complete small tails, automatic report/figure updates and dashboard18810.

**15 November: [CALL-leaf depth comparison](showdown_rank6/2026-11-15_02-14-15_5v5_call_leaf_depth_comparison.md).** Complete with action controls: four-ply P1/P2 wins vs hybrid152k **49.236% [48.923,49.548] / 49.439% [48.994,49.885]**; two-ply **45.860% [44.863,46.857] / 50.166% [49.468,50.864]**. No value network,512 CFR+ updates,256 trajectories/seat. Four-ply variance falls34x/26x for modest scoring overhead. Individual-seat figure, timings and verified local archive saved; GPU B idle, production paused.

**14 November: [Deterministic leaves and action features](showdown_rank6/2026-11-14_19-57-11_deterministic_leaf_and_action_feature_screen.md).** Complete: shallow-game inputs and residual offset reduce fresh RMSE0.07814 to0.02875, with early-frontier and cost caveats. Fixed/profile-menu shortcuts lose accuracy; pretraining helps modestly. Larger network-free gameplay, CALL-floor audit, timings and four figures recorded. Nine checks pass; compact results backed up; production stays paused.

**14 November: [Matched half-CALL baseline fitting](showdown_rank6/2026-11-14_19-17-24_half_call_baseline_matched_fitting.md).** Complete: fixed-0.5 residual offset reduces fresh ply4 RMSE15.8% versus matched CALL (P1:26%,P2:13%); historical ply4/6/8 also improve. Identical inputs/data/minibatches, two cold seeds,20k updates each,8.5min total. Curves, paired intervals and limitations recorded; production learners stay paused.

**14 November: [Ply-4 supervision study](showdown_rank6/2026-11-14_18-06-11_ply4_supervision_study.md).** Complete: 953 fresh opening-frontier labels; all 22 refits retain B12. Early targets still move at 4x updates; fitting/search inference parity passes. One-action-then-CALL baseline screen improves raw P2 baseline error cheaply, without a policy-strength claim. Results, figure and next steps documented; production learners remain paused.

**14 November: [Protected early-query supervision](showdown_rank6/2026-11-14_16-14-14_pbs_protected_query_supervision.md).** Complete finite GPU B pilot: 813 query labels, including 274 opening-frontier and 631 complete-terminal targets. Fixed terminal precision inheritance; float64 checks pass; eight tests pass. Overall held-out error improves 10.6%, but opening-frontier error and CALL consistency do not improve. Figure, timing and limitations documented. Learners remain paused; long neural-search sensitivity remains unresolved.

**14 November: [Numerical audit, terminal solves and supervision design](showdown_rank6/2026-11-14_14-56-03_pbs_numerical_audit_terminal_solves_and_supervision.md).** Complete finite diagnostics on GPU B. Tuned terminal CFR+:35ms/0.63s/2.55s per PBS at8/12/14 raises; exact local gaps checked. Only2.25% of extra query labels are at public plies1–4. Long neural solves remain sensitive even in float64; exact-CALL control agrees closely. Twenty tests pass; numerical changes remain opt-in, supervision/restricted-game changes await discussion. Both learners paused; report includes figure and measured cost tables.

**14 November: [PBS plateau diagnostics](showdown_rank6/2026-11-14_11-35-00_pbs_plateau_diagnostic_plan.md).** Frozen A21/B12 audits, short refits, same-PBS depth tests and numerical checks, with figure and ranked next steps. Early query labels are scarce; extra fitting gave small gains; cancellation and tiny-regret ties expose search sensitivity. Both learners paused; faulty GPU A stopped with disk retained. No long run launched.

**14 November: [Stronger-target overnight review](showdown_rank6/2026-11-12_02-35-00_5v5_stronger_target_timing_and_storage.md#overnight-review-14-november-approximately-1100-utc).** A19/B11 balanced wins vs hybrid152k50.676%/50.562%; no resolved overnight improvement. Exact saved opening mixes oscillate despite similar scores. Updated figure, network diagnostics and compute breakdown; both runs continue.

**13 November: [Opening behaviour: hybrids versus search](showdown_rank6/2026-11-13_15-15-00_5v5_opening_policy_comparison.md).** Complete: exact first-action distributions for H074/H152/L030/A011/B005 over all 246 hands. Category shares, individual claims, concrete hand examples and the historical 4v4 comparison. Compact tables and verified report downloaded; A training resumed, B uninterrupted.

**13 November: [Frozen five-policy matrix and precision plan](showdown_rank6/2026-11-13_00-44-02_5v5_frozen_pairwise_matrix_and_precision.md).** Canonical H074/H152/L030/A011/B005, existing scores, ten matchups and fixed sample budgets. Saved-data analysis finds 37–45% residual variance attributable to cheap rollout noise; 4,096-rollout controls and shared-opening pools are the next precision improvements. Three compact models verified locally; no new GPU matches launched, both learners continue.

**12 November: [Stronger-target timings, cleanup and indefinite launch](showdown_rank6/2026-11-12_02-35-00_5v5_stronger_target_timing_and_storage.md).** Both cold learners running against hybrid152k, with4096/2048/512 search budgets and300k replay. Projected training: A84–87min at8192 trajectories, B158–160min at4096, excluding evaluation. GPU smokes and checkpoint reloads passed; dashboards18805/18810. Approved cleanup reclaimed79.8GiB on A; old learners remain paused.

**12 November: [Frozen target-budget diagnostic](showdown_rank6/2026-11-12_01-58-32_5v5_frozen_target_budget_diagnostic.md).** Complete:256 held-out PBSs on frozen A57,512/1024/2048/4096 updates,9.12GPU minutes total. Early root action mixtures change23.47%, versus under0.66% late; network/target RMSE remains~0.124. Figure, stratified targets/actions and interpretation recorded. Both learners paused atA58/B53; no new cold run.

**11 November: [Frozen-network opening update comparison](showdown_rank6/2026-11-11_09-48-14_5v5_frozen_opening_update_comparison.md).** GPU A safely pauses for512/2048/4096 opening updates on one frozen network,256 paired trajectories per seat. Shared opening computation preserves each budget's linear sampling and belief handoff. Later search unchanged; automatic training resume. Diagnostic panel on18805; GPU B continues.

**11 November: [Cold broad versus selective CFR-AVG](showdown_rank6/2026-11-11_01-56-31_5v5_cold_broad_and_selective_cfr_avg.md).** Both retain A's CALL-residual representation and share a four-ply opening within each run. A uses broad adaptive depth; B uses independently selected, GPU-batched forests guided by hybrid74k. Correctness gates, throughput measurements, learning/evaluation recipe and bounded checkpoint storage are documented. Dashboards18805/18810.

**10 November: [Fixed-policy evaluation and attacker plan](showdown_rank6/2026-11-10_17-50-05_5v5_fixed_policy_evaluation_and_attackers.md).** Independent 512/seat confirmations complete: cheap hybrid rollout controls reduce variance 6.26x on B30 and 7.25x on A9 for under 2% runtime overhead. Balanced wins against hybrid74k: B30 50.616%, A9 50.388%; paired A9-minus-B30 -0.228pp [-0.502,+0.046]. Final figures and tables included, alongside the discussion of practical attackers. B training remains paused.

**10 November: [PBS representation screen and learning](showdown_rank6/2026-11-10_11-35-00_5v5_pbs_representation_screen.md).**40 fits: claim/range features give modest gains; warm weights matter much more. Shared decoders, conditional-opponent features and policy baselines offered no clear improvement. Selected warm feature model scored51.261% balanced vs hybrid74k; paired+0.549pp includes zero. Numerical gates, batch sweeps and figures recorded. Indefinite CFR-AVG learning on18805; first round added6271 labels and improved held-out error2.1%. B continues unchanged on18810.

**10 November: [Fixed-seat dual research](showdown_rank6/2026-11-10_00-40-47_5v5_fixed_seat_dual_research.md).** Shared deeper opening versus modified CFR-AVG, with fixed P1/P2 heads and no square-root inputs. A now paused for representation work; B continues. Dashboards18805/18810; cold round28 final balanced49.444%. Hybrid152k policy and152517 resume checkpoint backed up and verified locally (2.760GiB).

**9 November: [Adaptive-depth CFR-AVG plan](showdown_rank6/2026-11-09_15-04-17_5v5_adaptive_depth_cfr_avg_plan.md).** Shared four-ply opening, deeper later blocks and modified CFR-AVG validation plan. Followed by the two separately configured10November runs above.

**9 November: [Cold feature candidate: repeated learning](showdown_rank6/2026-11-09_11-19-04_5v5_cold_feature_continuation.md)** continues the exact cold CALL-residual checkpoint through six active hours of the warm branch's self-play/query-learning recipe. Original replay and saved Adam retained; warm pauses at a saved round boundary. Dashboard18810 overlays both curves. Tests whether repeated fresh data can recover the cold model's immediate regression despite its better historical-label fit.

**9 November: [5v5 PBS pipeline research](showdown_rank6/2026-11-09_01-15-00_5v5_pbs_pipeline_research.md)** audits replay, fitting, CALL features, label drift, average-belief queries and cheap internal targets. Cold lower-RMSE model lost2.66pp; warm model preserved play. Six-hour fresh-learning continuation launched02:34UTC on18810, with both alternating half-step query distributions captured. Includes paired scores and summary figures.

**8 November: [Fresh data and query learning](showdown_rank6/2026-11-08_02-55-00_5v5_fresh_data_and_query_learning.md)** launched02:56UTC: fresh network/Adam/empty replay,200k-row capacity, larger collections and labels from actual internal queries. GPU parity/smoke/batch sweeps passed;12h run on dashboard18810. Hybrid74k is evaluation only.

**7-8 November: [Refresh4 stronger-target learning](showdown_rank6/2026-11-07_23-01-00_5v5_refresh4_stronger_target_learning.md)** completed round68: balanced46.751% versus starting48.694%, paired-1.943pp[-2.772,-1.114], mainly P2 deterioration. Final scores and replay/target interpretation recorded.

**7 November: [Round49 neural refresh](showdown_rank6/2026-11-07_18-46-00_5v5_round49_neural_leaf_refresh.md)** completed512/seat matches. Refresh4 gives1.42× speed, balanced48.694% versus47.970% baseline (paired+0.724pp[−0.001,+1.449]); refresh8 loses P2 strength. No longer-search follow-up launched; research training stays paused.

**7 November: [Round49 search-budget comparison](showdown_rank6/2026-11-07_16-09-00_5v5_round49_search_budget_comparison.md)** completed128–4096 updates at512 trajectories/seat. Balanced win46.607%→47.970% from1024→4096, paired+1.363pp[+0.467,+2.260]; P2 gains offset a P1 decline. Final table and figure recorded.

**7 November: [Belief-weighted self-play and stronger search](showdown_rank6/2026-11-07_04-41-00_5v5_weighted_selfplay_and_stronger_search.md)** launched a 12h run at05:12:57UTC with the specialised solver, bounded values, weighted fitting/validation, mixed search budgets and early/deeper targets. Fresh learning gates passed; occupancy changes added1.96x collection speed. Hybrid is evaluation only. Dashboard18810.

**7 November: [Specialised two-action solver and hybrid initialisation](showdown_rank6/2026-11-07_04-01-00_5v5_two_action_solver_and_hybrid_initialisation.md)** completed: **1.72x faster target collection** beyond the compact implementation; 15 tests and full-size backup checks pass. Hybrid initialisation helps the searched policy, but the hybrid itself remains stronger as P2. Six policy comparisons, CIs and batch sweeps through 1,024. Research training remains paused; results on18810.

**7 November: [5v5 PBS complete-round speed](showdown_rank6/2026-11-07_02-37-00_5v5_pbs_complete_round_speed.md)** measured **6.27x faster complete rounds** and **8.35x faster matches**. The small paired74k screen flags a P1 loss of2.35pp; P2 is unchanged within uncertainty. All fits selected their starting weights. Completed03:25:56; original round59 remains paused; results on18810.

**7 November: [PBS next experiments and compute scaling](showdown_rank6/2026-11-07_02-26-57_pbs_next_experiments_and_compute_scaling.md)** ranks frozen-network search comparisons, learned initialisation, stronger targets and solver optimisations. Includes a bounded sparse card-removal transform benchmark. The enabling step is now running in the complete-round comparison above.

**7 November: [5v5 PBS value/search speed](showdown_rank6/2026-11-07_01-30-00_5v5_pbs_value_search_speed.md)** pauses research training for exact range-contribution caching, a616-input value model, matched fitting comparisons and GPU batch sweeps. Live progress on18810.

**6 November: [5v5 PBS opening-depth comparison](showdown_rank6/2026-11-06_10-55-03_5v5_pbs_opening_depth_comparison.md)** pauses training after round29 and compares depth two throughout with a full depth-four opening, using the same network and 74k opponent. Paired 512-trajectory evaluations per seat, live CIs on dashboard18810.

**5 November: [5v5 PBS continuous research](showdown_rank6/2026-11-05_15-18-00_5v5_pbs_continuous_research.md)** starts fresh depth-two neural block learning against the frozen74k showdown hybrid in both seats. Initial12h review window, no deadline; tuned batch8, exact calls,1280-trajectory initial evaluations. [Dashboard18810](http://localhost:18810).

**5 November: [69-claim PBS overnight learning](69_claim/2026-11-05_02-40-00_69_claim_pbs_overnight_learning.md)** scales depth-two neural block search with GPU batch tuning, persistent Adam and fixed B/J/mu11/rho07 evaluations. Dashboard18809.

**5 November: [69-claim match evaluation optimization](69_claim/2026-11-05_03-35-00_69_claim_match_evaluation_optimization.md)** measures production search cost, fixes poor batch occupancy, and tests unbiased variance reduction against independent confirmation. Training paused during these benchmarks.

**4 November: [PBS30 value recipe screen](30_claim/2026-11-04_21-17-00_30_claim_value_recipe_screen.md)** tests extra fitting, bounded values, full-support search and internal query training data from the same round61 checkpoint. Completed; independent confirmation found no established improvement. Old D1 evaluations remain paused.

**4 November: [PBS30 integrated D1 queries](30_claim/2026-11-04_17-35-00_30_claim_integrated_d1_response_service.md)** implements exact fresh-iterate means, conditional opening sampling and persistent attacker caches; also investigates GPU numerical repeatability and batch sensitivity.

**4 November: [PBS30 range evaluation](30_claim/2026-11-04_16-30-00_30_claim_range_evaluation.md)** integrates private hands along public trajectories, preserves hidden search randomness and benchmarks precision per GPU minute against binary game scoring.

**4 November: [PBS30 recipe audit](30_claim/2026-11-04_14-40-00_30_claim_pbs_recipe_audit.md)** reviews code, saved targets and ReBeL conventions; finds out-of-range values, frequent belief resets and a97% collection compute share; ranks concrete next recipes.

**4 November: [30-claim PBS overnight learning](30_claim/2026-11-04_04-41-47_30_claim_pbs_overnight_learning.md)** scales repeated depth-two neural block search to30 claims, with persistent Adam, fresh-randomness D1 evaluations, GPU batch tuning and resumable overnight training. [Dashboard18808](http://localhost:18808).

**4 November: [Oracle/network comparison](showdown_rank6/2026-11-04_03-10-00_pbs18_oracle_network_comparison.md)** measures current value error against terminal solves and isolates opening leaf values while holding matched terminal deployment fixed.

**4 November: [Depth-two neural block learning](showdown_rank6/2026-11-04_00-40-00_pbs18_neural_block_learning.md)** trains a shared value network from repeated sampled block searches, with exact calls and no new terminal teachers. Sixteen rounds completed; round16 gap2.32338% with32 hidden seeds, independently verified.

**3 November: [Depth-two matched oracle](showdown_rank6/2026-11-03_23-20-00_pbs18_depth2_matched_oracle.md)** tests shallow opening search with measured-accuracy terminal values, matching deployed continuations, and exact integration over opening iterates. Full-BR checkpoints and independent final verification are automatic.

**3 November: [PBS18 deployment comparison](showdown_rank6/2026-11-03_18-00-17_pbs18_search_deployment_comparison.md)** compares depth-four/six block play, hidden sampled iterates and per-action replanning with full-BR checks and boundary-reach graphs. [Sampled per-action follow-up](showdown_rank6/2026-11-03_22-20-45_pbs18_sampled_per_action_resolving.md) tests the missing combination at both depths. [Bootstrapped value learning](showdown_rank6/2026-11-03_18-10-00_pbs18_bootstrapped_value_learning.md) tests bounded-search targets without new early terminal teachers.

**3 November: [ReBeL handoff code audit](showdown_rank6/2026-11-03_23-00-00_pbs18_rebel_handoff_code_audit.md)** checks retained blocks, sampled beliefs, reach-weighted averaging and the per-action terminal-average exception against the reference implementation.

**3 November: [PBS18 convergence audit](showdown_rank6/2026-11-03_15-49-25_pbs18_convergence_audit.md)** explains the shallow-search plateau, block deployment, targeted value training, and independently verified low exact gaps. [Original iterative training](showdown_rank6/2026-11-03_05-50-19_pbs18_iterative_value_training.md) and [initial pilot](showdown_rank6/2026-11-03_05-03-00_pbs18_value_and_search.md) retain the earlier recipe and hidden-randomness evaluation history.

**3 November: [Late-claim coverage/projection screen](showdown_rank6/2026-11-03_03-10-00_claim_restriction_screen.md)** tests public nearest/family candidate sets against fresh unrestricted D1 on 2v2, 3v5 and 5v5, with paired CIs and coverage conditional on raising. [ReBeL implementation review](showdown_rank6/2026-11-03_03-10-00_rebel_plan_review.md) identifies range-normalization, counterfactual-value, averaging, handoff and evaluation requirements.

**3 November: [ReBeL for Showdown: design and staged plan](showdown_rank6/2026-11-03_02-53-04_rebel_plan_for_showdown.md)** (Claude; proposal, for Codex review). The value network takes last claim, actor and both beliefs, with no history. Each search iteration recomputes the leaf beliefs. Play uses a sampled iteration, not the average. Stages: 18-claim with exact leaves, then a learned value network, then six-rank 2v2/2v3/3v2 with exact D1, then 3v3+ with restriction inside search. Each stage lists its checks.

**3 November: [Scaling review and late-claim restriction](showdown_rank6/2026-11-03_02-10-51_scaling_review_and_late_claim_restriction.md)** (Claude; proposal, for review). The direct-D1 gap roughly doubles per card from about seven cards in play, and per-update progress is slowing (α ≈ 0.3–0.5). The tabular prefix cannot reach 13 ranks. Proposes full claims early, a small public candidate set later, and cheap coverage/projection tests first.

**1 November: [2v5 CFR optimization and million-game precision](showdown_rank6/2026-11-01_05-00-00_2v5_cfr_optimization_and_precision.md).** Real-table CPU gathering dominated updates.16 gather workers give~2.9× faster CFR; deterministic update equality passed. Single-column attacks use GPU values. Rolling checkpoint shrank4.86→0.39GiB with verified lossless compression. Historical scores extended to1,048,576 games.

**1 November: [Three-GPU review, graphs and storage recovery](showdown_rank6/2026-11-01_04-45-00_three_gpu_review.md).** 5v4/4v5 gaps roughly halved; 5v3/3v5 improve more slowly. 2v5 candidate1 has no clear overall gain: P2 regresses under optimized-start evaluation. Two queues hit storage limits; approved meta cleanup and resume, 5v3/3v5 still paused. Dashboards restored.

**2v5 four-claim meta refinement (31 October):** [Method, first result and batch sweeps](showdown_rank6/2026-10-31_13-00-00_2v5_four_claim_meta.md). Both seats optimize two early decisions with a frozen25k suffix and growing D1 menus. The5090 is now dedicated to meta work;4v4 is parked. P2 candidate1 direct-D1 wins65.628%; stronger evaluation pending. [Meta dashboard18807](http://localhost:18807).

**Fresh5v4/4v5 hybrids (31 October):** [Recipe, rental and checks](showdown_rank6/2026-10-31_01-00-00_5v4_4v5_hybrid_rotation.md). New5090 at$0.644/hour, four tabular public moves then neural; hourly alternation,1M->8M ramp, no gap stopping rule. [Dashboard18806](http://localhost:18806). Existing4v4/2v5/5v3/3v5 now stop at a completed0.5% D1 gap.

**Fresh 4v4 hybrid (30 October):** [Recipe and launch checks](showdown_rank6/2026-10-30_23-15-10_fresh_4v4_hybrid.md). Four public decisions tabular, jointly trained neural suffix, default initialization. Alternates hourly with2v5 on [dashboard18804](http://localhost:18804);5v2 parked at0.370% direct-D1 gap.

**Four-game Showdown hybrid rotation (29 October):** [Recipe, checks and operation](showdown_rank6/2026-10-29_05-13-16_four_hybrid_rotation.md). Resume 2v3-hybrid; fresh 2v4/4v2/3v3 hybrids, four public decisions tabular then neural, repeated 60-minute visits. Per-game sweeps and neural-baseline overlays on [dashboard 18804](http://localhost:18804).

**Fresh 3v4/4v3 hybrids (29 October):** [Recipe, checks and efficiency sweeps](showdown_rank6/2026-10-29_04-05-34_3v4_4v3_hybrid_rotation.md). First four public decisions tabular, neural suffix, fresh initialization. Repeated one-hour visits on the cleared rho 5090. [Dashboard 18805](http://localhost:18805).

**Rho final results (29 October):** [Full series, 5k extension and figures](69_claim/2026-10-26_17-20-00_69_claim_rho_frozen_hybrid_suffix.md#final-results-completed-5k-diagnostic-29-october-write-up). Extended rho07 achieves **48.7711% [48.7436%, 48.7986%] P2 wins** against optimized early + own D1; paired gain **+0.3477 points** over original rho07. More fixed-menu solving helped after late meta iterations plateaued.


**Showdown rotating queue, 28 October:** [Recipe, tuning and operations](showdown_rank6/2026-10-28_01-33-43_rotating_asymmetric_neural_training.md). 2v2 paused at 4,447. Queue 2v3/3v2/2v4/4v2/3v3 receives repeated 75-minute visits, 1M then 2M edges/update, O4 + 1M-game/seat evaluation every 500 updates. [Dashboard](http://localhost:18804) includes allocation selector and CIs.

**Higher-sample evaluations complete, 27 October:** [Saved-attacker replay panel](69_claim/2026-10-27_22-19-05_showdown_rank6_precision_replay.md): optimized-start target wins **M10 48.6632%**, **Mu11 48.9085%** (1M each), **R06 48.0383%** (524k). Paired Mu11 advantage **+0.2452 pp [0.1541, 0.3364]**. Only these three policies were evaluated; no rho/S2 replays. Rho training automatically resumed; no continuation tables were rebuilt.

**Showdown 2v2 launched, 27 October:** [Recipe and batching checks](showdown_rank6/2026-10-27_23-24-00_2v2_batched_evaluation_and_launch_checks.md). Six ranks, 39 legal claims, 200k-edge neural CFR+; O4 publications at 250/500/1000/1500/2000, each evaluated at 1,048,576 games/seat. [Dashboard](http://localhost:18804). Training resumes automatically after evaluation.

**Earlier operational update, 27 October:** Mu VM **57859537 was destroyed with
explicit approval** after the verified compact backup. Unarchived continuation
columns are no longer retained remotely. Rho **55757575** continues; its local
dashboard tunnel is restored at **http://localhost:18801**. Earlier mu stop notes
below describe the preceding archival stage.

**Reviewed 27 October.** For policy selection and artifact locations, use [best policies by spec](../explainers/best_policies_by_spec.md). Recent outcomes are below; the later phase sections retain dated historical findings and plans. “Running” in an old entry describes that entry's date, not a live process check. Dashboard links require the relevant tunnel.

**18e ramp8m (paused for archival, 27 October):** [Recipe, results and laptop backup](18_claim/2026-10-27_00-12-00_18e_ramp8m.md#pause-and-backup-27-october). Best O4: **0.00108028 exact exploitability at 135 training minutes / update 17,989**. Cleanly paused at **19,767 updates / 172.2126 minutes** before the planned twenty-hour target. Best policy, rolling resumable checkpoint, all snapshots/logs and source dependencies are under `artifacts/cfr18e_archive_20261027/`; verification record and resume instructions accompany them. [All evaluation scores](../data/cfr18e_paused_evaluations_20261027.json). Instance **57888713 was destroyed with approval on 27 October at 03:52 UTC**; the backup is verified and dashboard 18804 is retired.

**18e probability tails (27 October):** [Exact rounding audit and policy heatmap](18_claim/2026-10-27_00-53-10_18e_o4_probability_tail_audit.md). Fifteen-minute O4: 0.006275 exact exploitability; dropping action probabilities below 0.1% gives 0.005421, while snapping ≥99%-pure rows gives 0.006181 and all-argmax gives 0.348352. Reach-weighted examples show substantial mixtures; tiny tails are only part of the residual. Production policy unchanged.

**Two optimized P2 decisions (M10 complete; remaining queue stopped 27 October):** [Fixed-target results and rho handoff](69_claim/2026-10-26_22-14-19_69_claim_two_optimized_p2_decisions.md). M10 P1 wins: D1 48.691%, one optimized decision 48.498%, two 48.671%; paired CIs show no demonstrated improvement. Two decisions increase P1 third-decision reach from 8.8% to 21.5%, but sampled construction overpredicts attack strength. User ended B/S evaluation and **rho resumed**, verified advancing from saved blocks. Results dashboard: **localhost:18803**; rho: **localhost:18801**.

**Mu final review (27 October; archived, GPU released):** [Matched mu11/M10 results and preservation](69_claim/2026-10-27_04-38-24_69_claim_mu11_m10_matched_final_review.md). With 524,288 games per cell, optimized-first + own-D1 P1 wins are **48.9804% for mu11 vs 48.8243% for M10**; paired gain **+0.1561 points [+0.0275, +0.2846]**. Ordinary D1 and B/J also show small positive gains. Late progress is flattening; mu instance **57859537 is stopped**, rho continues. Mu12's completed 4k policy and partial responder column are preserved. [Recipe and schedule history](69_claim/2026-10-26_20-20-33_69_claim_mu_frozen_hybrid_suffix.md). Verified **366 MiB compressed** laptop backup: `artifacts/cfr69_mu_archive_20261027/`; bulk columns remain on the stopped VM. Dashboard 18802 is intentionally offline.

**Mu port and machine comparison (26 October):** [Shared continuation builder, correctness checks and hardware measurements](69_claim/2026-10-26_18-00-00_69_claim_mu_port_and_machine_benchmarks.md). Mu supports the optimized three-claim path with correct P2 responder signs/ranges and full S's second-decision table. Matched throughput: original 5090 39.00, 3090 18.01, 6000D 37.26, expensive new 5090 39.15 histories/s. Those three test VMs were subsequently destroyed with permission. The cheaper **$0.56167/hour 5090, 150 GB disk**, was accepted and now runs mu; rho uses the original 5090. See the mu report for launch and pipeline checks.

**Rho series (28 October):** [Two P2 decisions with frozen hybrid S13500](69_claim/2026-10-26_17-20-00_69_claim_rho_frozen_hybrid_suffix.md). Rho08 continuation building is paused; the reconstructed rho07 extension completed5,000 updates. [Tensor precision replays](69_claim/2026-10-28_20-56-38_69_claim_rho_tensor_precision.md) now rescore saved optimized-start attackers and the extended direct-D1 curve. Historical R06's completed4.2M-game optimized-start score is **47.9974% [47.9705,48.0244]**. Dashboard: **localhost:18801**.

**Hybrid continuation behavior (26 October):** [B versus the learned suffixes at update 12,500](69_claim/2026-10-26_15-20-50_69_claim_hybrid_suffix_behavior.md). Direct same-history/private-hand comparisons from each seat's third decision onward: about 15% action TV, slightly more calling overall, slightly larger raises and generally higher entropy. Includes matched-context graphs, public-history examples, and how a new continuation column could serve both early reoptimization and the stronger P2 diagnostic. Training resumed after the short GPU audit.

**Overnight hybrid results (26 October):** [Strength, bidding changes and game-length figures at update 10,500](69_claim/2026-10-26_13-49-32_69_claim_hybrid_overnight_results.md). Own-fresh-D1 P1 wins fall 0.812 points while P2 gains 1.109; the combined gain is not yet clear relative to sampling noise. P1 high-card openings rise from 0.513% to 57.099%, and new self-play reaches P1's third decision 37.963% rather than 12.836%. Matched opponents separate each player's behavior changes. Training resumed after the short GPU audit.

**Research roadmap: 69 → 117 claims (26 October):** [Ranked avenues, historical evidence, stronger evaluation, continuation choices and continuous nested solving](69_claim/2026-10-26_06-04-00_69_and_117_claim_research_roadmap.md). A synthesis only; no new experiments launched. The proposed eight-rank/five-card game has 117 claims including one all-eight-ranks megastraight. Exact hand/history counts show why a scalable hybrid and learned continuation service are preferable to directly extending full R-style value tables.

**Fully trainable hybrid CFR+ (paused; final results reviewed 27 October):** [Recipe, final 13,500 scores and stronger-attack qualification](69_claim/2026-10-26_05-34-18_69_claim_fully_trainable_hybrid_cfr.md). Dashboard **localhost:18800** is a results monitor; training paused at 13,514. S at 13,500 scores 48.358% P1 / 49.344% P2 against own fresh D1. However, S2 wins only 45.094% against optimized early play + own D1, versus historical R06's 47.805%. [10,500 opening/game-length figures](69_claim/2026-10-26_13-49-32_69_claim_hybrid_overnight_results.md) and [12,500 suffix behavior](69_claim/2026-10-26_15-20-50_69_claim_hybrid_suffix_behavior.md) retain their original checkpoint labels. All dashboard evaluation snapshots are archived in the final report.

**V continuation adjustment screen (26 October, complete):** [Results, opening-behavior figure and interpretation](69_claim/2026-10-26_04-39-34_69_claim_v_brown_fixed_menu_screen.md#completed-comparison-and-opening-behavior). Three fresh 2,000-update solves use the retained M10 menu with Brown strengths 0, 0.5 and 1. High-card openings increase from 1.948% to 8.343% to 46.285%; own-fresh-D1 P1 wins decrease from 48.825% to 48.134% to 47.364%, while fixed B/J point estimates improve. Pure B, M02, M03 and M10 are scored on matched deals. Dashboard: localhost:18799, now including exact opening-family frequencies and changes. The hybrid queue remains paused after `roots10` completed.

**Hybrid improvement screen and documentation review (26 October, paused):** [Plan, launch record and first averaging results](69_claim/2026-10-26_03-23-38_69_claim_hybrid_improvement_screen.md). The original hybrid run is paused at 3,154. Frozen averaging tests found no clear fresh-D1 winner; the bounded training queue completed its control, roots30 and roots10 arms before pausing for V. Dashboard: localhost:18798. Outcome summaries and numerical evidence have also been added to the main M/Q/R reports and all three recent neural/hybrid reports. The [frozen cross-play diagnostic](69_claim/2026-10-26_03-03-13_69_claim_hybrid_crossplay_and_recipe_audit.md) finds useful suffix learning against training P2, but a fresh-D1 improvement remains unestablished.

**Hybrid tabular P2 + neural suffix (26 October):** [Experiment, results, averaging, checks and GPU timings](69_claim/2026-10-26_00-37-15_69_claim_hybrid_tabular_p2_neural_suffix.md). M10 remains fixed for P1; P2's first two decisions update in GPU CFR+ tables seeded from R06, with neural later play for both seats. At update 2,600, P1 fresh-D1 win is 49.0834%, paired change +0.0047 pp [-0.1150, +0.1244] from M10+B. Dashboard: localhost:18797. The preceding unrestricted-neural P2 run is paused at 4,157.

**Fixed M10 P1, unrestricted neural P2 (25 October):** [New experiment, checks, GPU timings and dashboard](69_claim/2026-10-25_19-21-47_69_claim_fixed_m10_unrestricted_p2_neural_cfr.md). Only P1's first two decisions are fixed; neural P2 adapts from its first response. Dashboard: localhost:18796. Fresh D1 evaluates unrestricted attacks, with paired changes against M10+B.

**M10/R06 neural suffix (25 October, paused at 1267):** [Experiment, D8M settings, validation and dashboard](69_claim/2026-10-25_15-52-00_69_claim_m10_r06_neural_suffix_cfr.md). Both players' first two decisions were fixed; both suffixes learned with fresh neural CFR+ replay. The paired diagnostic found P1 improvement under frozen opponent openings but regression against unrestricted D1. Old dashboard: localhost:18795. The [matched Q/R comparison and ablations](69_claim/2026-10-25_15-45-00_69_claim_qr_common_attack_and_p2_selection.md) explain selecting R06 for that run. R continuation building remains paused.

**M/Q/R completed results (reviewed 26 October):** [M02-M10 final-score trajectory](69_claim/2026-10-23_06-16-00_69_claim_nested_m09_continuation.md#outcome-review-recorded-26-october-2026), [Q01-Q09 results and optimized-early diagnostic](69_claim/2026-10-23_11-56-00_69_claim_p2_three_claim_meta_loop.md#outcome-review-recorded-26-october-2026), and [R01-R07 results and selection](69_claim/2026-10-24_16-57-57_69_claim_r_two_decision_meta_loop.md#outcome-review-recorded-26-october-2026). M's final scores flatten around M08-M10. Q's own optimized-early diagnostic improves from 41.7883% at Q01 to 45.2109% at Q08; R reaches roughly 48%. These are different restricted attacker families, not exact exploitability. Q09 and R07 lack completed own optimized-early scores in the audited files. The matched Q/R comparison supports using R06 as the documented suffix-training seed.

**Q01/Q02 P2 meta comparison (24 October):** [High-sample snapshot curves and frozen cross-attacks](69_claim/2026-10-24_01-19-20_69_claim_q01_q02_high_precision_and_cross_attack.md) show Q02 0.961 percentage points worse than Q01 against its own fresh P1 depth-one responder at 524,288 games per final snapshot. Q02 also loses 0.406 points against the frozen full-game Q01 attacker. The pure-B P2-side dashboard reference was corrected with a matched 524,288-game evaluation. This was an intermediate diagnosis; Q subsequently continued through Q09, as documented above.

Recent outcomes above cover 18e, M/Q/R, the hybrid suffix experiments, and mu/rho. Below, Phases 9–12 are mostly newest-first, followed by the original chronological Phases 1–8. A *discovered exploitability* score uses restricted responders and estimates a lower bound, not an exact best response. Recent reports usually give **the named player's win rate against an attacker**: higher is better for that player. D1, optimized early play + own frozen D1, and fixed-opponent matches are different tests. Their sampling CIs do not cover missed exploits; do not combine the P1 and P2 optimized-early scores as though they used an identical cutoff or measured exact exploitability.

| Phase | Main question | Current reading |
| --- | --- | --- |
| 12 | Can early tables and better later play improve 69 claims? | M10+B and R06+B are completed seat-specific references. Hybrid S changes behavior substantially but its P2 D1 gain fails the stronger early-optimization test. Mu/rho reoptimize early play for S suffixes; continuous safe resolving remains unestablished. |
| 11 | What moves the late neural CFR+ floor? | Larger updates helped; extra suffixes, wider expansion, more fit steps, and late LR changes did not clearly break the D8M band. |
| 10 | How should sparse traversal and regret learning be configured? | Sustained breadth and unit regret-record weights mattered; small-update runs approached a higher floor. |
| 9 | Did the recipe transfer from 18 to 30 claims? | One selected policy reached 0.017200 **exact** exploitability; sparse-Q follow-ups did not clearly beat full expansion. |
| 1–8 | Which neural approximations fail at 18 claims? | Aggregation, cumulative targets, regret fit, and O4 averaging were the main lessons. |

**Main CFR+ line refreshed (22 October; Claude):** Scores were re-fetched (02:13 UTC) and the [main-line figure](../figures/cfr69_plateau_main_line.png) and the [batch/LR figure](../figures/cfr69_late_regret_batch_lr_forks.png) were re-rendered. No main-line trainer is running. [Two-opportunity CALL averaging (CALL2)](69_claim/2026-10-19_03-00-00_69_claim_two_opportunity_call_averaging_fork.md) now has a final result: −0.0008 [−0.0012, −0.0005] against K24 early over the same iterations, but at 2.15 times the time per iteration it gains only −0.0006 to 0.0000 at matched time, and it stays +0.0017 above D8M's best window. Trainer logs for the whole 69-claim lineage, and the evaluator's per-snapshot summaries, are now saved in `artifacts/cfr69_mainline_logs_20261022/`.

**Where the main CFR+ results live:** The [recipe and lessons](../explainers/69_claim_neural_cfr_plus_recipe_and_lessons.md) synthesize the completed line; the [plateau-fork results](69_claim/2026-10-16_11-36-06_69_claim_plateau_forks_first_results.md) cover larger updates through D8M; the [overnight-floor diagnosis](69_claim/2026-10-18_12-03-58_69_claim_overnight_floor_diagnosis.md) covers the later D8M/W16/F480/L6 comparisons; the [suffix-variance results](69_claim/2026-10-18_13-08-27_69_claim_target_accuracy_and_variance_sources.md) cover S8X2 and K24 early; and the [late batch/LR forks](69_claim/2026-10-19_18-00-00_69_claim_late_regret_batch_lr_forks.md) cover the final controlled training comparisons. The [average-weight study](69_claim/2026-10-16_00-44-33_69_claim_average_weights_and_plateau.md) contains its own frozen O4 results. Locally, `artifacts/cfr69_mainline_logs_20261022/` holds logs/evaluator summaries and `artifacts/cfr69_mainline_selection_20261022/` holds 13 verified O4 snapshots plus two verified trainer checkpoints, which have been the only remaining trainer checkpoints since the VM's were deleted on 24 October 2026; neither is a full VM mirror.

## Phase 12: local resolving, continuation menus and hybrid play (19–27 October)

**R-series launch (24 October):** [Two-decision P2 meta loop](69_claim/2026-10-24_16-57-57_69_claim_r_two_decision_meta_loop.md) starts with B + CALL and adds fresh full D1 responders. The new [dashboard](http://127.0.0.1:18794/) reports P2 win rates, CIs, CFR+ checkpoints, continuation progress, and optimized-early + own-D1 diagnostics. Q remains paused.

**Four-action P2 implementation (24 October):** [Compact storage and complete CFR+ update benchmarks](69_claim/2026-10-24_15-15-00_69_claim_p2_four_action_storage_and_cfr_benchmark.md) implement direct compressed rollout output, resumable blocks, batched host/GPU access, and packed second-decision strategies. Full-size benchmarks with eleven menu options project to **26 minutes for the 2,000-update schedule**, or **64 minutes in a profile with many more raises**. These use replicated pilot values for timing, not a training dataset. Real stored values and independent recursive updates passed correctness checks. Q remains paused after Q09; initial policies for the new loop are not yet selected.

**Four-action P2 cost pilot (24 October):** The [timing and storage breakdown](69_claim/2026-10-24_13-35-00_69_claim_p2_four_action_cost_pilot.md) measures a proposed joint solve of P2's first two decisions. A 4,096-history panel projects to **2.7 hours per new responder column** on one 5090; deterministic CALL pruning avoids rollouts for 94% of compatible entries. Full-size host access, compact storage, worker/batch sweeps, and correctness checks are included. The larger CFR solve remains unbenchmarked end to end. The Q loop is paused after Q09 and its completed responder column; only the approved old guarded-LP continuation cache was deleted.

**Q continuation throughput (24 October):** The [complete timing review and allocation fix](69_claim/2026-10-24_00-22-22_69_claim_q_end_to_end_optimization.md) reduced a representative 512-root batch from **152.2 to 42.1 seconds**, with all **7.25 million** saved values identical. Disabling costly NumPy huge-page requests, reusing random-draw buffers, stable native grouping, and longer worker lifetimes address the main measured overhead. A 2,048-root check sustained **11.55 roots/s**, projecting roughly **1.3 hours per full column** for the same responder. Q02 resumed with these settings; the report includes timing and memory figures.

**M08 plus guarded Call-horizon resolves (23 October):** The [receding local LP experiment](69_claim/2026-10-23_06-15-00_69_claim_m08_receding_call_horizon_lp.md) keeps M08's first two P1 decisions and solves the later ones on demand against an exact one-reply Call-horizon game. On 1,024 paired deals per opponent it gained +0.235 percentage points against B, +0.188 against J, and +0.490 against a frozen M08 depth-one responder. Only the last paired interval excludes zero; a fresh responder to the new policy remains to be measured.

**Recursive continuation smoke (22 October):** The [69-claim exact-terminal nested test](69_claim/2026-10-22_20-55-00_69_claim_nested_terminal_smoke.md) invokes a new P1 CFR+ solve at every later decision and uses no B continuation. It verifies reach handoff and terminal calls, but even its restricted two-raise opponent menu grows from 8 solves at last claim 62 to 144 at 56. The next full-game design needs bounded sampled trajectories rather than exhaustive recursive expansion.

**Bounded sampled continuation (22 October):** The [early-root 5090 timing](69_claim/2026-10-22_21-10-00_69_claim_bounded_sampled_nested_continuation.md) sampled complete games through on-demand later local resolves. At one third-decision root, all 37 legal raises and 53,280 trajectories took 15.83 s in the inner benchmark, with 294 distinct later solves. This establishes cost feasibility for a restricted menu, not a solver-ready leaf table or a safe improved policy.

**Third-decision meta expansion (22 October):** The [four-round M08 suffix experiment](69_claim/2026-10-22_21-36-00_69_claim_third_decision_global_meta_expansion.md) starts from the saved 438-root policy, adds a fresh whole-game depth-one responder each round, processes 500 new roots per round, revisits saved roots, and evaluates complete snapshots. Its aim is to test whether repeated attacker feedback helps where the earlier fixed-menu coverage run did not.

**M08 plus sparse third-decision suffix (22 October):** [Alternating early tables and a sparse suffix](69_claim/2026-10-22_17-02-00_69_claim_alternating_sparse_suffix.md) records the fixed-M08 implementation, batched GPU lookup, fresh-D1 root discovery, guarded local meta iterations, and complete-policy smoke evaluations. The first accepted roots have negligible measured whole-game effect; responder-weighted coverage and continuation-rollout cost are the next scale questions.

**Fixed-menu third-decision coverage (22 October):** [B/J/Call/R7 CFR+ at many roots](69_claim/2026-10-22_17-20-00_69_claim_fixed_menu_third_decision_coverage.md) removes per-root responder generation, times 100 versus 500 CFR+ updates, and describes the budgeted root-coverage run, snapshots, dashboard, and whole-game evaluation.

**What changed:** A late-claim re-solve can be quick at a reached root, but claim-60+ P1 decisions occur in only about 2.3% of measured games, and the [late whole-game test](69_claim/2026-10-19_21-11-16_69_claim_late_resolve_vs_j.md) found no clear gain. Work moved to the opening and first response, where local changes affect many more games. The first [multivalued opening solve](69_claim/2026-10-19_22-44-00_69_claim_opening_multivalue_result.md) gained against fixed J but became much weaker to its own responder. This is why later experiments use opponent menus and fresh-responder tests rather than reporting only fixed-opponent wins. The earlier [sparse start-depth-three pilot](69_claim/2026-10-21_19-22-00_69_claim_start_depth3_tabular_pilot.md) also made P1 substantially worse against B and J; more visits and sparse-row fallback did not repair it.

**Two distinct solver lines:** The [first-response series](69_claim/2026-10-20_13-30-00_69_claim_guarded_first_response_first_iteration.md) kept P22's opening, changed P1's response at a selected panel of public roots, and followed B thereafter. Its guard protected only the sampled, finite continuation menu; a fresh whole-game responder exposed weaknesses. The [nested full-table series](69_claim/2026-10-21_22-06-00_69_claim_nested_first_meta_iteration.md) instead jointly solves P1's opening and first response, P2's first reply, and a B/J/Call continuation menu after the third claim. It adds a new frozen P2 responder column each meta-iteration. These are different policy classes and objectives: compare each candidate with its own fresh responder, and do not equate fixed-B/J wins or a menu guard with safety.

**Completed M trajectory:** M01 won 44.6693% against its own fresh D1, M02 46.9272%, and M03 48.3185%. Later gains flatten: M08 (4k updates) **48.8676% [48.7273, 49.0078]**, M09 (5k) **48.8737% [48.7369, 49.0106]**, M10 (6k) **48.8246% [48.6899, 48.9593]**. M10 is the completed P1 reference, not evidence of a unique best snapshot. All retain B from P1's third decision. Pair-heavy openings become dominant, while performance against fixed J declines; this does not establish equilibrium optimality. See the [final M02–M10 score table](69_claim/2026-10-23_06-16-00_69_claim_nested_m09_continuation.md#outcome-review-recorded-26-october-2026), [policy/behavior comparisons](69_claim/2026-10-22_02-04-36_69_claim_nested_m02_policy_comparison.md), and [M01 method](69_claim/2026-10-21_22-06-00_69_claim_nested_first_meta_iteration.md). The later mu line repeats early optimization with S1 instead of B; it is a separate experiment.

**Frozen continuation values (22 October):** The [first benchmark and its coverage audit](69_claim/2026-10-22_02-32-52_69_claim_frozen_continuation_benchmark.md) had 24,112 independently labelled B/J leaves, but 68% were near-certain calls versus 7.5% of third claims in measured play. Its groups also changed P1's hand along with P2's, so they could not assess the solver's hand-conditioned choices. **The proposed v2 is now built and verified**, not merely planned: 663,360 leaves, including 20,000 M03/B on-policy states, 96 complete P1 decision groups, 288 P2-menu groups, and separate uniform coverage, with two independent 128-rollout label streams. It is an evaluation set, not a trained value model. Judge a model by posterior-weighted *decision value lost* and guard error as well as reach-stratified prediction error, not pooled RMSE. The [value-model handoff](69_claim/2026-10-22_01-14-58_69_claim_continuation_value_model_handoff.md) and [feasibility probe](69_claim/2026-10-21_21-08-00_69_claim_batched_nested_value_feasibility.md) explain why the old D8M Q is not a calibrated B/J leaf predictor and why adding exact claim truth helped the new model but did not solve early-claim error.

**Next unresolved step:** The [on-demand local resolver](69_claim/2026-10-22_00-00-00_69_claim_online_nested_resolve_implementation.md) computes calls exactly and samples B/J suffixes only where needed. The [policy handoff](69_claim/2026-10-22_02-33-40_69_claim_nested_policy_handoff.md) propagates prior P1 action reach through subsequent local resolves. Both passed small-game or rare-root wiring checks, not a whole-game quality test. A playable repeated-resolve wrapper, independent held-out guard checks, and fresh stronger-response evaluation are still required.

**Nested policy handoff (22 October):** [P22 with a new first response or a saved meta first response, followed by later local resolves](69_claim/2026-10-22_02-33-40_69_claim_nested_policy_handoff.md). Range and root-gadget opt-out wiring have small-game tests and rare-root CPU smokes; whole-game quality is unmeasured.

**Historical nested run status (22 October):** The [M03 snapshot and metrics](69_claim/2026-10-22_03-57-00_69_claim_nested_m03_result_and_continuation.md) were saved on the laptop; the dashboard's M03 final point was corrected from update 1,000 to update 2,000. M04 was building its responder column then; the completed M10 outcome is linked above. [Historical dashboard](http://127.0.0.1:18789/).

**Paused for optimization (21 October):** [First-only R1 batching and parallel-root pilot](69_claim/2026-10-21_05-35-00_69_claim_r1_batching_parallel_pilot.md) found an exact-value 1.6–2.1× root speedup from precomputing the first P2 choice per hand, plus promising two- and four-process throughput. The clean P-series worker remains paused after P01 and 32 saved R1 columns; the pilot has not been integrated into that worker.

**Historical run (21 October):** [Clean cheap-responder P-series restart](69_claim/2026-10-21_04-56-00_69_claim_clean_cheap_responder_restart.md) started from P22+B, rebuilt R1 onward with the corrected batched lookahead, and used one P2 responder decision followed by B for the new continuation columns. It has a separate [dashboard](http://127.0.0.1:18787/) with the score trend. The old P02-P04 training columns were affected by the same bug as their original evaluation; R0 and P01 training were unaffected. The [guarded-LP continuation](69_claim/2026-10-21_15-21-00_69_claim_guarded_lp_continuation.md) later replaced this run.

**Evaluation correction (21 October):** [Current whole-game score table and 100-to-200 comparison](69_claim/2026-10-21_04-46-00_69_claim_corrected_depth_one_rescore.md). Batched responder lookahead bypassed saved P1 response rows at two-claim histories. Earlier P1 scores against a policy-specific depth-one responder are invalid for composite policies with saved response tables. Fixed B/J results are unaffected. P01–P04 and the guard-objective LP mixes have now been rescored. Of the corrected candidates, P22+B leads at 45.9225% P1 wins against its own fresh depth-one responder.

**B/J-conditioned guarded objective (21 October):** [Re-solve 200 first-response roots with a 50/50 B/J hand-range objective](69_claim/2026-10-21_04-00-00_69_claim_b_j_range_objective.md). P1 gained +0.5071 pp versus fixed B, +0.8070 pp versus fixed J, and +1.8943 pp [1.8178, 1.9708] against each policy's own corrected approximate depth-one responder on paired deals. Corrected P1 win rates are 41.9388% for the original 200-root LP and 43.8331% for the 50/50 policy. The old 49.7467% and 49.2825% scores are withdrawn. The 200-root policy is saved on the running VM.

**B-continuation attacker plan (21 October):** [Improve a playable P2 attacker against fixed 69-claim P1 policies](69_claim/2026-10-21_03-54-50_69_claim_b_continuation_attacker_plan.md). Value each P2 action by following B thereafter, freeze the resulting policy, and compare it with fixed B and the corrected depth-one responder. The unguarded policy is a known weak control; the P22 + 200-root guarded policy is the main target. The corrected depth-one responder is much stronger against these policies than the previously reported faulty version.

**Guarded versus unguarded menu expansion (20 October):** [Same new responder column, two LP objectives](69_claim/2026-10-20_20-19-00_69_claim_guarded_vs_unguarded_menu_expansion.md). The fixed B/J results remain valid: the unguarded policy lost 3.319 pp against J and 2.895 pp against B. Its old depth-one score is withdrawn; the corrected score is in the B-continuation attacker plan. Other composite-policy depth-one rows in this report need corrected rescoring.

**Guard objective test (20 October):** [Constrained entered-game LP on P04's first-response roots](69_claim/2026-10-20_19-15-00_69_claim_guard_objective_test.md) gained +0.5226 pp against fixed J and +0.4872 pp against fixed B, but lost **2.0591 pp** against each policy's own corrected depth-one responder: P04 wins 44.3954%, full LP only 42.3363%. An unused R4 continuation also exposed guard violations. The original guarded run is paused after P04; its policies and partially collected R4 column are preserved on the running VM.

**Guarded P22 first-response baseline (20 October):** [First result and full method](69_claim/2026-10-20_13-30-00_69_claim_guarded_first_response_first_iteration.md). The [larger paired rescore and iteration-2 analysis](69_claim/2026-10-20_16-08-00_69_claim_guarded_first_response_precision_and_cost.md) now gives corrected P01/P02 depth-one scores: 44.6756% and 44.5588% P1 wins, versus 45.9225% for P22+B. The run later reached P04 and was paused for the guard-objective test above. [Live dashboard](http://127.0.0.1:18785/) through the local SSH tunnel; [original plan](69_claim/2026-10-20_05-00-27_69_claim_p22_first_response_resolve_plan.md).

**First-only responder pilot (20 October):** [First-only R1 versus full R1](69_claim/2026-10-20_16-45-00_69_claim_first_only_responder_pilot.md) reused the completed full-R1 values from iteration 2. The new column took **22.5 minutes**, versus **121 minutes** of summed root work for full R1. Its old policy-specific depth-one comparison is withdrawn because of the responder overlay bug. The main run is now paused at P04 as noted above.

**69-claim response strategy analysis (20 October):** [Where the v2 resolver moves probability mass](69_claim/2026-10-20_13-58-00_69_claim_first_response_strategy_mass.md) compares all 100 saved response tables to B, weighted by exact first-response reach against B and J. Conditional on the selected roots, `CALL` rises by 3.45–3.62 percentage points, pair raises fall by 4.55–5.12 points, and the remaining raises travel farther. The report includes a figure, key public roots and hand rows, and comparison with earlier opening policies.

**69-claim responder-cache and root-coverage pilot (20 October):** [Persistent R22 choices and exact first-response root mass](69_claim/2026-10-20_06-45-30_69_claim_responder_cache_and_root_coverage.md) cut the same 131k-row continuation from 11.76 s cold to 0.69 s in a new process using a source-checked cache. A saved 100-root panel balanced across B, J, and R22 covers 73.79%, 69.50%, and 63.44% of their games at 10.47% of the exhaustive leaf-row workload. A first complete overlay can resolve that panel and use B elsewhere, then face a fresh responder; no policy score has been measured.

**69-claim first-response speed follow-up (20 October):** [GPU CFR+ and a one-step responder option](69_claim/2026-10-20_06-08-21_69_claim_first_response_speed_followup.md) cut a synthetic 500-iteration local solve from 8.49 s on CPU to 0.169 s on the 5090 with matching float64 output. A one-step R22 continuation took 4.66 s cold plus 0.66 s per extra rollout at `(11,12)`, versus 29–77 s cold for full R22. This is a cheaper opponent menu, not yet a tested policy improvement. The next design targets sampled roots and an amortized response policy.

**69-claim first-response value benchmark (20 October):** [On-demand local leaves on the 5090](69_claim/2026-10-20_05-54-06_69_claim_first_response_value_benchmark.md) measured full local B/J continuations in under a second at the common `(11,12)` root; frozen depth-one R22 took 29–77 seconds on a cold pass there and 129 seconds at `(0,1)`. A synthetic 500-iteration tabular solve took 18–21 seconds. The current full depth-one responder requests all 2,346 public first-response roots, making a full meta iteration a tens-of-hours prospect; no resolver policy or game score was produced.

**69-claim opening-policy result (19 October):** [Multivalued opening leaves](69_claim/2026-10-19_22-44-00_69_claim_opening_multivalue_result.md) changed 76% of sampled opening actions. One-continuation solving gained +0.228 percentage points against J on 200,000 paired first-seat games, but lost 26.15 points against a depth-one responder tailored to the modified opening. Three-option solving did not improve the J score and also lost badly to its tailored responder. Adding an exact immediate-CALL leaf made the fixed-J score 0.400 points worse on fresh deals and did not repair responder vulnerability. See the [original plan](69_claim/2026-10-19_21-47-49_69_claim_opening_multivalue_policy_plan.md); the [claim-56 plan](69_claim/2026-10-19_21-41-34_69_claim_multivalue_depth_limit_plan.md) remains optional solver calibration.

**69-claim late resolver versus J (19 October):** [On-demand claim-60 CFR+ against the June policy](69_claim/2026-10-19_21-11-16_69_claim_late_resolve_vs_j.md) tested 20,000 paired prefix games per seat, with exact evaluation of each triggered suffix. The modified policy's estimated win-rate change was +0.007 percentage points [−0.005, +0.019] versus the pinned D8M snapshot: no demonstrated gain against J. Most of the point estimate came from full-house roots in the second seat; rare individual roots had large losses and gains.

**69-claim late CFR+ pilot (19 October):** [Frozen full-suffix solves at four late public histories](69_claim/2026-10-19_20-13-53_69_claim_fixed_late_cfr_plus_pilot.md) modestly reduced the snapshot depth-one responder's conditional win probability, mostly in one responder seat. A 100-iteration solve took 1–4 seconds; 500–2,000 iterations added little at these roots. The four exact histories covered 9 of 10,000 sampled blueprint games, so this is a local result, not a whole-game score or a safe-resolving guarantee.

**69-claim late reach (19 October):** [Where games end and when the blueprint can resolve](69_claim/2026-10-19_18-28-34_69_claim_reach_and_late_decisions.md) measures the full terminal-claim distribution and seat-specific chance of a blueprint decision at claim ID 60+, in self-play and against a depth-one CALL responder. At this pinned D8M snapshot, a blueprint seat gets such a decision in about 2.33% of self-play games and 2.34–2.42% against the responder.

## Phase 11: large-update neural CFR+ at 69 claims (16–20 October)

**Late regret batch and LR forks (20 October):** [S8X2_K24 with batch 16,384, LR 1e-4, or both](69_claim/2026-10-19_18-00-00_69_claim_late_regret_batch_lr_forks.md), from K24's iteration-46,593 checkpoint to 47,232 (about 15B extra edges each). Only the larger batch at LR 3e-4 moved the score: −0.0007 [−0.0010, −0.0004] against the control over ten snapshots, at 21% more time per iteration. That puts it level with D8M's best window, not below. Lower LR did nothing, alone or with the larger batch, although all three arms fitted their own targets more cleanly.

**Two-suffix result (19 October, 14:59 UTC):** [S8X2 and K24 early](69_claim/2026-10-18_13-08-27_69_claim_target_accuracy_and_variance_sources.md#results-for-s8x2-and-k24-early-19-october-1459-utc-claude). Averaging two continuations per expanded claim does not lower the floor. S8X2 (8M edges) ends at 128.7B, +0.0010 [−0.0007, +0.0027] against D8M's best window; K24 early (24M edges, about D8M's roots per iteration at 2.2 times the time) is level from 65B to 136B and +0.0009 [−0.0002, +0.0019] against that window. Fit statistics barely change, so continuation noise looks unlikely to be the main cause.

**Capacity and hardware proposal (19 October):** [Would bigger networks or bigger GPUs help?](69_claim/2026-10-19_00-48-10_69_claim_network_capacity_and_gpu_choice.md) collects what we know (the 30-claim GPU benchmark, 69-claim microbatch limits, where an iteration's time goes, the noisy-fit audit) and lists measurements, cheapest first: O4 refits at other widths, a frozen regret-capacity check, a 5090 profile, then possibly one rental. Nothing has run.

**Frozen 69-claim fitting audit (18 October):** [Early versus late regret fitting](69_claim/2026-10-18_13-05-13_69_claim_early_vs_late_frozen_regret_fit.md) compared independent sampled targets at 40.61B and 86.69B edges. The 120-step/4,096-row fit increased held-out target MSE at both checkpoints; a 16,384-row batch reduced that deterioration, while 480 steps did not. This is an offline diagnostic, not a demonstrated average-policy improvement. The neural main-line trainers and evaluator were subsequently paused; the newer nested work is separate.

**Diagnosis (18 October, 10:56 UTC):** [The overnight floor](69_claim/2026-10-18_12-03-58_69_claim_overnight_floor_diagnosis.md). D8M has been flat for about 30B edges (78–82B against 53–57B: +0.0012 [−0.0002, +0.0026]). W16 matches it, F480 matches it per edge at 1.65 times the cost, and L6 (LR 6e-4) is worse by 0.0016 [0.0010, 0.0022]. The current policy scores 0.139 against the average's 0.084, and every regret update ends further from its targets than it started (`e/n` 1.04–1.22, ranked like the scores). D8M's best snapshot (58B, 0.0839) beats J 53.43%, only +0.02 [−0.04, +0.08] over D4M at 39B. Proposed: pause L6 and W16, fork D8M at LR 1e-4 and with `aggregate_then_clip_on_read`, and run three offline diagnostics.

**Result (17 October, updated 12:07 UTC):** [Plateau forks](69_claim/2026-10-16_11-36-06_69_claim_plateau_forks_first_results.md). From A2_L3_FORK at 30,000 iterations, D (1M edges per iteration, 120 regret steps) falls from 0.131 to **0.115** in 3B extra edges, against the unchanged control's 0.127 (paired difference −0.013 [−0.016, −0.011]); lower LR and extra fitting steps do nothing measurable. Larger updates keep improving in steps, with flat stretches of up to 7B: D4M (4M edges) reaches **0.091** at 33B, 0.040 below the fork point. D8M (8M edges) matches D4M per edge at 6.3 training minutes per 1B against 7.9. Traversal is now two thirds of training time, a third of wall-clock time goes to O4 snapshots and arm rotation, and the O4 average lags about 17B edges. D4M at 33B beats J 53.41% head to head (D4M at 17B 53.34%, D2M at 10B 53.26%, A2 52.32%).

## Phase 10: 69-claim expansion and unit-weight screens (13–15 October)

**Unit regret-record weights (15 October):** [The completed unit-weight screen](69_claim/2026-10-15_04-35-00_69_claim_unit_weight_overnight_screen.md) follows the initial weight intervention. Removing the inverse-path *loss weight* made the full/8/8 recipe substantially stronger early; it did **not** remove inclusion-probability corrections inside sampled action values or the separate strategy-record weights. A2 and A3 both improved from 1B to about 3–4B intended edges, then levelled near 0.13 on the depth-one CALL-leaf evaluator. This was a change in the learning signal, not proof that the late 69-claim floor had disappeared.

**Historical screen (14 October):** [Ten-arm expansion, fitting and LR screen](69_claim/2026-10-14_16-18-15_69_claim_expansion_fitting_and_lr_screen.md) on a second 5090, from scratch: sustained caps 12/16/24, percentage caps 25%/50%, 48/96 regret steps, higher LRs, and a fresh full/8/8 reference. Same 200k-edge controller and evaluator; both screens shared dashboard **18783**. This screen was stopped; its later analysis is in the [work-units explainer](../explainers/training_work_units_roots_edges_updates_and_fitting.md).

**Historical screen (14 October):** [18-arm small-budget expansion/LR screen](69_claim/2026-10-14_07-19-33_69_claim_small_budget_expansion_lr_screen.md): nine expansion schedules × two fixed regret LRs, from scratch, approximately 200k own-claim edges/update. Arms rotated on the 5090 in 500-iteration blocks; O4 policies were evaluated on a separate VM. Dashboard: **18783**. The screen was later stopped after the unit-weight follow-up; see the [work-units explainer](../explainers/training_work_units_roots_edges_updates_and_fitting.md).

**69-claim results (14 October):** [Compute allocation screen](69_claim/2026-10-13_14-45-41_69_claim_compute_allocation_screen.md): fixed-LR training is complete; `1e-4` leads this opponent panel. The deployed schedule was **full/2/2/...**, not the previously reported full/4/2. [Expansion timing and schedule verification](69_claim/2026-10-14_00-15-01_69_claim_expansion_profile.md) established feasible wider budgets, including full/20/10/2. [Depth-one continuation pilot](69_claim/2026-10-13_22-25-18_69_claim_depth1_frozen_continuation.md): learned leaves did not beat the much cheaper CALL control.

**Historical evaluation (14 October):** [Saved-snapshot depth-one CALL evaluation](69_claim/2026-10-14_00-43-33_69_claim_saved_snapshot_depth1_call.md) evaluated existing O4 policies and J/S references, reusing June's completed pilot rows. Results and confidence intervals appeared alongside panel strength on port 18782. This used the evaluator GPU; no new policy training was launched.

**Edge-allocation run (14 October):** [Maintained-edge expansion](69_claim/2026-10-14_01-15-34_69_claim_edge_matched_expansion.md) compared full/4/2, full/8/2, full/4/3 and full/20/10/2 from scratch. The intended own-edge target changed from 10M to 6M after the trees shrank. All four reached 60-minute O4 snapshots, but the proposed 120-minute run was paused rather than completed. The [natural-units explainer](../explainers/training_work_units_roots_edges_updates_and_fitting.md) contains the later cross-arm work-axis analysis.

**Result (15 October):** [A2 (LR 1e-3) continued to 4B edges, and against J](69_claim/2026-10-15_18-31-48_69_claim_a2_lr1e3_extension.md). Then-best 69-claim policy: depth-one 0.131 at 3B edges (67 minutes), flat from 2.5B. It beats J head to head 52.0–52.3% (W1-8 at 1.5B: 51.25%), still rising while the depth-one score is flat. The continuation also moved Q refits to every 500 iterations, which removes the loss sawtooth. **Update (16 October):** an LR-drop fork (3e-4 from 20,000 to 30,000 iterations) stays flat at 0.130, so this early plateau was not fixed by that LR drop.

**Diagnostic (15 October):** [Regret-fit loss curves of the unit-weight arms](69_claim/2026-10-15_16-36-46_69_claim_regret_fit_loss_curves.md). The mean fitting loss does not rank recipes (Spearman 0.12 with score); the share of the gap each fit closes does (−0.80). Each recursive-Q refit cuts the regret loss by 6–12%, and refits run only every 5 measured minutes, which also confounds the fit-steps comparison. Within-fit step traces are pending.

**Historical design (15 October):** [Regret-record weights, then regret LR × fit steps, then additive Q expansion](69_claim/2026-10-15_01-05-46_69_claim_regret_weights_lr_steps_and_additive_q.md). The screens fit regrets on about 0.1–3% effective rows because of path importance weights. The subsequent [unit-weight screen](69_claim/2026-10-15_04-35-00_69_claim_unit_weight_overnight_screen.md) established the weight change; the additive-Q proposal was not thereby validated.

## Phase 9: 30-claim scale-up and evaluation (8–13 October)

**Two long 30-claim runs:** The [first 1,440-minute run](30_claim/2026-10-03_05-12-43_30_claim_first_run.md) compared 512- and 2,048-wide regret networks: the wider arm kept improving and finished around 0.019–0.020 on its precise depth-two screen, whereas the smaller arm stalled. The later [RTX 5090 run](30_claim/2026-10-06_16-30-00_30_claim_rtx5090_current_run.md) had an overly aggressive inverse regret-LR decline; its [constant-`1e-4` fork](30_claim/2026-10-06_23-58-18_30_claim_5090_regret_lr_fork.md) produced the selected 1,110-minute policy. Extending a [second `5e-5` fork](30_claim/2026-10-09_10-23-24_30_claim_lr5e5_continuation.md) did not establish a sustained gain over `1e-4` on paired depth-two screens. The exact 0.017200 result below applies **only** to the selected 5090 policy, not the first-run W2048 arm or the `5e-5` fork.

**Completed (12 October):** [Full own expansion with recursive Q at opponent nodes](30_claim/2026-10-11_22-46-19_30_claim_full_expansion_recursive_q.md) ran for 1,200 measured minutes. Its best depth-two score was 0.01329 at 930m; it did not clearly beat the archived full-expansion reference, and there was no matched no-Q control.

**Historical design (12 October), the two blockers for 69 claims:**

- An [adaptive regret learning rate](18_claim/2026-10-12_10-00-00_18_claim_adaptive_regret_lr_controller.md): an m/n controller against a lower-floor schedule and plain SGD at 18 claims, after probes on saved 18- and 30-claim checkpoints. Then a 30-claim fork.
- [Own-claim expansion at a 69-claim budget](30_claim/2026-10-12_10-30-00_30_claim_low_budget_own_expansion.md): a frozen-checkpoint estimator audit of allocation rules at 2–4 optional claims per node, then low-budget training forks against the current caps. **Budget design revised 13 October** by [own expansion by decision](69_claim/2026-10-13_02-22-41_69_claim_own_expansion_by_decision.md): the [69-claim full-expansion pilot](69_claim/2026-10-13_01-40-07_full_own_expansion_pilot.md) measured the uniform-play tree, full expansion and per-node caps both compound with depth, and the proposal is full first decision, a small second-decision budget, then one sampled claim with Q, tested at 30 claims against full expansion.

### Sampled-expansion follow-ups (9–11 October)

**[First own-action Q fork](30_claim/2026-10-09_18-14-10_30_claim_first_decision_full_q_fork.md)** compared a zero baseline with refreshed Q under `30/12/6` own-claim caps. Q fitted sampled returns well, but did not deliver a clear 120-minute policy gain; the capped recipe lagged a historical full-expansion run per iteration, with other recipe differences.

**[Recursive Q](30_claim/2026-10-10_00-40-00_30_claim_recursive_q_baseline.md)** corrected opponent-node returns as well as own-action estimates. It beat own-only Q in a matched 120-minute comparison (0.02408 versus 0.02768 depth-two discovered exploitability). Its own-only control did not run to 540 minutes, so its later 0.01963 score is not a matched late comparison.

**[Wider Q](30_claim/2026-10-10_22-39-41_30_claim_recursive_q_width_512.md)** showed no clear advantage for width 512 over 256 by 330 minutes. **[Risk guidance](30_claim/2026-10-10_23-55-16_30_claim_risk_guided_expansion.md)** did not consistently improve on the recursive-Q control. **[Decision-aware risk](30_claim/2026-10-11_11-25-31_30_claim_decision_aware_risk_allocation.md)** saved edges but only about 1% iteration time in a matched window, with a slightly worse final paired depth-two score. **[Two opponent replies](30_claim/2026-10-11_04-47-24_30_claim_opponent_branching_with_recursive_q.md)** sharply increased work and overflowing regret-row data without an observed quality gain.

**[Work-axis comparison](../explainers/30_claim_recursive_q_work_comparison.md):** the risk-guided run expanded about 68% of the own-claim edges available on its sampled layers. The historical full-expansion run remains stronger per root, but did not log claim edges, so an equal-edge full-versus-capped verdict is unavailable. These 30-claim numbers are depth-two discovered lower bounds; unlike the 18-claim reference they are not exact exploitabilities.

**Exact 30-claim result (9 October):** [Streaming exact best response](30_claim/2026-10-09_00-00-00_30_claim_streaming_exact_br.md) measured the selected 1,110-minute 5090 fork policy at **0.017200 exact exploitability**. Its earlier depth-2 estimate was 0.012447 ± 0.002847 (95% Monte Carlo half-width). The point gap is about 0.00475; the other 30-claim policies still have only depth-2 scores.

**New CPU-only 30-claim pilot (8 October):** [Can a few opponent hands approximate call averaging?](30_claim/2026-10-08_15-20-00_30_claim_call_value_hand_sampling.md) tests exact versus sampled call values on saved 120m and 1110m policies. Claim-stratified sampling helps on common shallow histories, but fails on deliberately deep histories; selective exact averaging at early call opportunities is the next trainer-level test.

**Completed 18-claim action-sampling pilot (8 October and follow-ups):** [Partial opponent and traverser action expansion](18_claim/2026-10-08_16-00-00_partial_action_expansion.md) compared full own expansion, a four-claim cap, extra opponent branching, and a frozen learned action-value baseline. At 20 measured minutes the full arm's exact average-policy exploitability was 0.01335 versus 0.03464 for cap four; the extra opponent split did not establish a fixed-time gain, and the matched frozen-Q continuation ended worse than its zero-baseline control. This is a small-game pilot, not a verdict on sparse expansion at 69 claims.

This page links every Markdown experiment report in the folder. The highlights above are selective; detailed methods, graphs, and limitations remain in each report. Background and synthesis live in the [explainers index](../explainers/README.md), including [best policies by spec](../explainers/best_policies_by_spec.md) and the [69-claim neural recipe](../explainers/69_claim_neural_cfr_plus_recipe_and_lessons.md). The [docs front page](../README.md) links these entry points.

Reports live in [`18_claim/`](18_claim/), which includes the five earliest six-claim toy-game reports, [`30_claim/`](30_claim/), and [`69_claim/`](69_claim/).

### Supporting reports

The chronological highlights above are selective. These additional reports complete the index; a dated proposal or pilot is not necessarily a completed policy result.

- **30-claim hardware and fitting:** [5090 traversal batches](30_claim/2026-10-06_15-59-35_30_claim_rtx5090_traversal_batch_tradeoffs.md), [average width](30_claim/2026-10-06_16-21-24_30_claim_average_width_feasibility.md), [regret-LR fork](30_claim/2026-10-06_23-58-18_30_claim_5090_regret_lr_fork.md), [5e-5 continuation](30_claim/2026-10-09_10-23-24_30_claim_lr5e5_continuation.md).
- **30-claim expansion and throughput:** [adaptive expansion and value baseline](30_claim/2026-10-09_17-09-58_30_claim_adaptive_expansion_and_value_baseline.md), [1110m traversal profile](30_claim/2026-10-11_20-06-00_30_claim_1110_traversal_profile.md), [single-GPU root throughput](30_claim/2026-10-12_22-39-34_30_claim_single_gpu_root_throughput.md), [fitted continuation leaf](30_claim/2026-10-13_00-20-06_30_claim_fitted_continuation_leaf.md), [sparse edge selection](30_claim/2026-10-13_02-56-48_30_claim_sparse_edge_selection.md).
- **69-claim early sparse-Q and allocation:** [sparse-Q overnight](69_claim/2026-10-13_03-41-46_69_claim_sparse_q_adaptive_overnight.md), [frozen E20-to-E43 tree size](69_claim/2026-10-14_06-15-44_69_claim_frozen_e20_to_e43.md), [small-budget calibration](69_claim/2026-10-14_07-01-49_69_claim_small_budget_allocation_calibration.md).
- **69-claim traversal and fit pilots:** [frontier-row batching](69_claim/2026-10-14_18-15-00_69_claim_frontier_row_batching.md), [live microbatch controller](69_claim/2026-10-14_20-10-33_69_claim_live_microbatch_controller.md), [precision comparison](69_claim/2026-10-15_04-15-00_69_claim_precision_comparison.md), [O4 fit schedule](69_claim/2026-10-16_01-56-12_69_claim_o4_fit_schedule_sweep.md).
- **69-claim plateau diagnostics and designs:** [average-history, target-noise and regret-objective proposal](69_claim/2026-10-16_18-12-13_69_claim_average_history_target_noise_and_regret_objective.md), [current/recent versus historical average](69_claim/2026-10-18_01-28-00_69_claim_current_recent_vs_historical_average.md), [full-CALL averaging cost](69_claim/2026-10-19_02-08-15_69_claim_full_call_averaging_cost_and_cache.md).
- **69-claim opening and response:** [batched opening values](69_claim/2026-10-20_01-08-00_69_claim_batched_opening_values.md), [opening meta-iteration](69_claim/2026-10-20_01-09-00_69_claim_opening_meta_iteration.md), [200-root first-only LP](69_claim/2026-10-21_00-56-00_69_claim_panel200_first_only_lp.md), [headroom target](69_claim/2026-10-21_15-46-00_69_claim_headroom_target_pilot.md).
- **69-claim nested follow-ups:** [tabular rollout values](69_claim/2026-10-21_19-02-00_69_claim_tabular_nested_rollout_values.md), [start-depth-three pilot](69_claim/2026-10-21_19-22-00_69_claim_start_depth3_tabular_pilot.md), [nested scale and value model](69_claim/2026-10-21_20-49-00_69_claim_nested_scale_and_value_model_probe.md), [batched nested-value feasibility](69_claim/2026-10-21_21-08-00_69_claim_batched_nested_value_feasibility.md), [online resolve implementation](69_claim/2026-10-22_00-00-00_69_claim_online_nested_resolve_implementation.md), [continuation-value model handoff](69_claim/2026-10-22_01-14-58_69_claim_continuation_value_model_handoff.md).

## How to read the numbers

- **Exploitability** is exact (exact best response) unless marked otherwise. It is the first-seat best-response win probability plus the second-seat one, minus one. Lower is better; 0 is an equilibrium.
- **Almost every training run is one seed.** The older 18-claim snapshots often scattered by about ±15%; that is not a universal error bar for 30- or 69-claim runs. Trust paired comparisons and several snapshots rather than one selected minimum.
- **Important caveat for older neural results.** Until 1 October, every *neural-average* number was computed by the **online average network**. That network turned out to be about **5× more exploitable** than the exact average of the same training trajectory (see Phase 5). So those older numbers mostly measure the averager, not regret learning, and **comparisons between regret recipes made through it are weak**. They are marked "online average" below.
- "Table" or "tabular" means regrets stored exactly per information set (no regret network). "Exact average" means the true own-reach-weighted linear average, accumulated exactly.
- Phases 1–8 use the **18-claim** spec (`r4_s4_h2`, RankHigh/Pair/TwoPair/Trips, suit symmetry) unless stated. The first five experiments use a six-claim toy game. Phases 9–12 explicitly name the larger game.
- **Reference point:** exact full-tree CFR+ reaches 0.00197 at 10,350 iterations (January 2026 benchmark). The [exact reference comparison](../explainers/claim_exact_reference_comparison.md) puts it on the same axes as our best sampled and neural runs.

## Current takeaways from 30 and 69 claims

- **30 claims:** one selected O4 policy has 0.017200 **exact** exploitability. Its depth-two estimate was lower, 0.012447 ± 0.002847 (95% Monte Carlo half-width); that calibration is for this policy, not every later game. The capped recursive-Q family did not clearly beat the archived full-expansion reference at matched evidence. See the [exact-BR report](30_claim/2026-10-09_00-00-00_30_claim_streaming_exact_br.md) and [30-claim work comparison](../explainers/30_claim_recursive_q_work_comparison.md).
- **69 claims, neural blueprint:** unit regret-record weights and then larger edge budgets per update were the clearest gains. The selected D8M O4 policy scored about 0.084 against the depth-one CALL-leaf responder, **not** an exact best response. More fitting, wider expansion, two suffixes, late LR changes, and exact averaging of two CALL opportunities did not establish a lower long-run band at comparable work. See the [recipe synthesis](../explainers/69_claim_neural_cfr_plus_recipe_and_lessons.md).
- **69 claims, beyond the blueprint:** first-response LP policies exposed a batched-evaluation bug; corrected scores supersede the earlier responder comparisons. Shallow nested solving is promising, but its 2026-10-22 whole-game win rates against freshly trained approximate responders are not directly comparable to the blueprint's exploitability estimate or a safety guarantee. See the [corrected rescore](69_claim/2026-10-21_04-46-00_69_claim_corrected_depth_one_rescore.md) and [latest nested result](69_claim/2026-10-22_03-57-00_69_claim_nested_m03_result_and_continuation.md).

## Earlier methodological conclusions (mostly 18 claims, through 5 October)

| # | Finding | Confidence | Key evidence |
| --- | --- | --- | --- |
| 1 | **Cumulative regret targets beat normalized `/t` targets** for neural regrets. | High | Cumulative regret scale; table forks |
| 2 | **Average sampled targets before clipping** (aggregate then clip) rather than clipping each sample. The 1.5× positive-entry loss weight makes no difference. | High at 18 claims | Clip-order runs; target factorial; clip-on-read and plain-MSE study |
| 3 | **Use the conditional update; no reach factor.** Reach-weighted (N/K) neural targets failed. In tables reach weighting helped modestly, but it **is not being pursued**: at 30 claims most sets are visited at most once per iteration, so visit counts say almost nothing about reach. Sampled conditional tables beat exact full-tree CFR+ per iteration early (about 2× at 1k) but have a shallower late slope. | High | Tabular bridge; cumulative regret scale; exact reference comparison |
| 4 | **Average with an online network plus O4 refits, and use a large reservoir.** The online network alone was about 5× worse than exact. O4 (warm, 5k steps, batch 16,384, cosine) removes most of that. A fresh refit fails in long runs (2.30× exact at 31.5k iterations): the warm start carries information the reservoir has evicted. With **8M records per player, O4 matches exact averaging** by samples. | High | Average-fit studies; long-run check; Part B O4 follow-up |
| 5 | **Samples, not iterations, set the result, and K should ramp up and never decrease.** With tables, constant K from 256 to 16,384 agree within about 15% at matched roots (about roots^−0.55). Lowering K late hurts within a few hundred iterations. A rising K is best per root. Compare runs with different K schedules **by cumulative roots**, not by iteration. | High | Part B and continuation; O4 follow-up |
| 6 | **Regret-network step size mattered in the 18-claim comparison with a table.** CFR+ regrets accumulate, so each iteration's update shrinks relative to the stored value (about 0.25% at iteration 13,000). A fixed-rate fit (24 Adam steps at `1e-3`) moved the outputs two to seven times further than that. Decaying the regret LR from iteration 1,000 (1/t, floored at `1e-4`) brought the network close to the best table per sample in that setting. This is historical evidence, not a validated 69-claim LR schedule. | High at 18 claims | Regret-fit probe; O_sqrt/O_inverse; C forks |
| 7 | **Bootstrapped regret targets are fine; the network's capacity at visited sets is fine.** Teacher forcing to the true table was worse (N/T). Distillation with policy targets matched every frequently visited set exactly. | High | N/T; distillation |
| 8 | **Discounting and quadratic averaging don't matter here; keep CFR+ with linear averaging.** All variants are within about 9% of linear CFR+ at matched iterations. Vanilla CFR diverges on our conditional-mean increments. | Medium | Tabular discounting, exact-average rerun |
| 9 | **Clip on read is worse than aggregate then clip at 18 claims**, where most rows are repeat visits; so is the hybrid. It may matter at 30+ claims, where single visits dominate. | Medium | Clip-on-read and plain-MSE study |
| 10 | **Exact call averaging removes target noise.** Scoring each call by its exact expectation over the opponent's hands (unbiased) gives about 0.6–0.7× per iteration early. Its benefit fades as visits per set grow, and costs about 1.3× per iteration at 18 claims. It should matter more at 30 claims (2.6–4.5 rows per set). | Medium–high | Neural recipe ablations (arm O) |
| 11 | **Player 2 is the weak seat late, and rebalancing roots helps, but less once the decay is in.** Player 1's traversals produce about 5× the regret records. Giving player 2 more roots at equal traversal work (arm P) gives 0.75–0.85× C late, mostly in player 2's strategy, though player 2 still rose late. On top of the decay (O_inverse_P) the gain is about 0.9×, all in player 1's strategy. The probe shows player 2's network generalising badly to unvisited sets. | Medium | Neural recipe ablations (arm P); regret-fit probe |
| 12 | **Claim-probability input features help little at 18 claims** (about 0.92–0.95× late). They may matter more where generalisation dominates. | Low | Neural recipe ablations (arm F) |
| 13 | **Evaluate with depth-limited expectimax using exact beliefs.** Depth 3 recovers 99–100% of exact at 18 claims, and depth 2 92–100%. At 30 claims, depth 3 ≈ depth 2 under the current leaf rule. The fitted-return responder finds nothing near equilibrium. | High at 18 claims | Approximate BR calibration; precise 30-claim screens |

## Phase 1: diagnosing the update on a six-claim toy game (27–28 September)

**[Sampled regret targets](18_claim/2026-09-27_23-28-05_cfr_plus_sampled_targets_cpu.md)**
- *What:* checked whether the traverser estimates action values correctly, and whether clipping each noisy sample biases regret targets.
- *Found:* pre-clip root values were unbiased. Clipping each sample inflated targets (mean 0.347 against 0.144 exact). In a tabular model, aggregating before clipping halved exploitability (0.016 against 0.032 at 200 iterations).

**[Exact shadow ledger](18_claim/2026-09-27_23-58-30_cfr_plus_shadow_neural_cpu.md)**
- *What:* ran an independent exact ledger alongside a neural run, to separate average-network error from regret error.
- *Found:* the learned average was about 11% worse than the exact average of the policies actually played, by 300 iterations. Root regret targets were biased upwards.

**[Neural clip order](18_claim/2026-09-28_01-04-50_cfr_plus_neural_clip_order_cpu.md)** and **[its longer run](18_claim/2026-09-28_01-17-33_cfr_plus_neural_clip_order_long_cpu.md)**
- *What:* put aggregate-then-clip into the real neural trainer.
- *Found:* about 44–48% less exploitable, persisting to 800 iterations (0.018 against 0.034).

**[Depth target audit](18_claim/2026-09-28_01-47-35_cfr_plus_neural_depth_target_audit_cpu.md)**
- *What:* compared neural targets with exact targets at every depth, not just the root.
- *Found:* aggregation reduced target error at most depths, though not uniformly. Deep information sets had too little data to judge.

## Phase 2: aggregation and traversal count at 18 claims (28 September; online average)

**[18-claim target order](18_claim/2026-09-28_02-34-03_cfr_plus_18_claim_target_order_cpu.md)**
- *What:* aggregate-then-clip against clip-each on the 18-claim game, 75 minutes each, then aggregate alone extended to 105 minutes.
- *Found:* aggregate was better at every snapshot (0.035 against 0.042 at 75 minutes), then flattened near 0.035.

**[Target × traversal factorial](18_claim/2026-09-28_13-29-00_18_claim_target_sampling_factorial.md)**
- *What:* {clip-each, aggregate} × {1,024, 4,096 roots} × 2 seeds, 330 minutes each, normalized units.
- *Found:* aggregate won 86 of 88 matched comparisons, about 20% lower at the end. No stable time-matched winner between root counts. Late progress stalled around 0.02–0.03 (online average).

## Phase 3: reach, units and where the neural loop loses ground (29 September)

**[Tabular bridge](18_claim/2026-09-29_01-42-50_18_claim_tabular_bridge.md)**
- *What:* six tabular arms with an exact average, varying how reach (`q`) and the conditional advantage (`g`) are estimated. No networks.
- *Found:* at 300 minutes, exact 0.0114, sampled reach 0.0117, **ignoring reach 0.0367 (3.2× worse)**, sampled value 0.0135, sampled both 0.0075, conditional only 0.0108. Sampling is not what creates the neural plateau; reach matters.

**[Low-root tabular bridge](18_claim/2026-09-29_12-57-52_18_claim_low_root_tabular_bridge.md)**
- *What:* the bridge's sample-both and conditional arms at 128, 256 and 512 roots.
- *Found:* fewer roots were clearly worse and barely faster. Iteration time is dominated by full-table sweeps, not sampling.

**[Cumulative regret and sampled reach](18_claim/2026-09-29_11-14-31_18_claim_cumulative_regret_scale.md)**
- *What:* removed `/t` (cumulative units), with and without an N/K reach multiplier.
- *Found:* **N/K failed badly** (0.46–0.56). **Cumulative conditional beat normalized** (0.0086 at 240 minutes against about 0.027). It was extended to 1,200 minutes, about 0.0065 at the end (online average).

**[Visit-count multiplier (N)](18_claim/2026-09-29_19-54-06_18_claim_cumulative_visit_count.md)**
- *What:* cumulative targets multiplied by visit count N instead of N/K.
- *Found:* learned, but worse than conditional (0.0125 at 600 minutes). Reach-style multipliers don't help neural targets.

**[Late-checkpoint update audit](18_claim/2026-09-29_13-47-16_18_claim_late_checkpoint_update_audit.md)**
- *What:* one regret update at two 330-minute checkpoints, comparing the old, exact-target, sampled-target and fitted-network policies.
- *Found:* fitting error exceeded sampling error, but inconsistently between seeds. Not conclusive alone.

**[O/E/S/N audit and tabular regret fork](18_claim/2026-09-29_14-30-00_18_claim_oens_longitudinal_and_regret_table_fork.md)**
- *What:* a seed-31 normalized run with repeated one-step audits; an exact-`g` rescue; then a fork replacing the regret network with a table at 300 minutes.
- *Found:* the normalized run plateaued at 0.02–0.026, and audit distances didn't track the plateau. Exact-`g` was too slow to judge. **The table fork improved 0.0222 → best 0.0024** (final 0.0044 at 70.8k iterations), implicating the neural regret loop.

## Phase 4: fitting, clipping and discounting (30 September)

**[Regret fit-steps sweep](18_claim/2026-09-30_00-55-10_18_claim_regret_fit_steps_sweep.md)**
- *What:* GPU forks from a 645-minute cumulative checkpoint with 24, 96 and 384 regret fit steps, plus a tabular fork from the same checkpoint.
- *Found:* no gain from more steps up to 23.7k–36.5k iterations (online average). The **same-source table reached 0.0035 at 72k**, but its gains came after about 40k iterations, so **the sweep was too short to conclude**. The GPU was about 8× faster than CPU per iteration.

**[Clip on read, hybrid and aggregate-then-clip with plain MSE](18_claim/2026-09-30_10-37-00_18_claim_clip_on_read_and_aggregation_mse.md)**
- *What:* three regret-target constructions with plain MSE against the 1.5×-weighted aggregate-then-clip reference, 4,096 roots: clip on read (per-visit signed targets, 330 minutes), the hybrid (group mean left signed, clip on read, 600 minutes) and aggregate-then-clip (600 minutes).
- *Found:* **plain-MSE aggregate-then-clip matches the weighted run** within about 10% per iteration, so the positive weight is unnecessary. The hybrid is 1.3–1.7× worse throughout; clip on read is about 1.2× worse and stalls after about 6k iterations. All averaged with the online average network.

**[Tabular discounting](18_claim/2026-09-30_00-55-09_18_claim_tabular_discounting.md)**
- *What:* tabular regrets with a neural average, 4,096 roots: CFR, CFR+ (linear and quadratic average), DCFR+, DCFR exact and visited-only.
- *First screen:* at about 45-50k iterations, the online averages were E 0.0039, A 0.0043, B 0.0050, C 0.0051, D 0.0056 (VM). Vanilla CFR reached about 0.22. These values did not distinguish the rules because the online neural average was too noisy.
- *Exact-average rerun:* all five new arms completed 540 minutes. E (visited-only DCFR) finished at 0.001303, D at 0.001374, C at 0.001433, B at 0.001471; V worsened to 0.1775. Existing control A finished at 0.001264 and was better by equal time, while D and E were about 4-9% better than A's interpolated curve at matched iterations. These are one-seed leads, not a settled DCFR ranking.

**[Offline average fitting](18_claim/2026-09-30_21-47-00_18_claim_offline_average_fitting.md)**
- *What:* on `exact4096` checkpoints, compared the exact average, the online neural average and refits of the online network.
- *Found:* **the exact average was 4.6–5.7× less exploitable** than the online average from the same trajectory. More steps of the online recipe did not help.

**[Batched bridge controls](18_claim/2026-09-30_00-55-09_18_claim_tabular_discounting.md)** (reported in the discounting note)
- *What:* the missing cells of an {exact, neural average} × {1,024, 4,096 roots} grid, all with tabular regrets.
- *Found:* **exact average, 4,096 roots: 0.0013 at 17.9k iterations**, better than exact CFR+ per iteration early but with a shallower late slope (see the [exact reference comparison](../explainers/claim_exact_reference_comparison.md)). This run is arm A of the discounting rerun. Exact average at 1,024 roots was about 3× worse. Under the neural average, the root counts were indistinguishable (`neural1024`: 0.0047 at 163k).

## Phase 5: fixing the average and testing the regret network (1 October)

**[Average fit: optimizer and objective](18_claim/2026-10-01_00-58-40_18_claim_average_fit_optimizer_and_objective.md)**
- *What:* refit recipes on three frozen checkpoints: learning-rate schedule, batch size, cross-entropy vs MSE, warm vs fresh.
- *Found:* **O4 (cosine 1e-3 → 1e-5, batch 16,384, 5k steps, warm)** reached 0.0058 / 0.0046 / 0.0032 against exact 0.0052 / 0.0044 / 0.0028, removing about 97–99% of the excess. MSE was not better. Fresh 20k was close.

**[Neural CFR+ with O4 refits (CPU)](18_claim/2026-10-01_07-56-40_18_claim_neural_o4_refit_cpu.md)**
- *What:* full neural runs (cumulative, aggregate, plain MSE) at 1,024 and 4,096 roots, with an O4 refit every 15 minutes.
- *Found (600 minutes):* **4,096 roots: refit 0.0032 at 11.9k iterations** (online 0.0098). **1,024 roots: refit 0.0046 at 22.6k, rising to 0.0060 by 31k.** About 2× tabular plus exact at matched iterations. The report frames the four runs as a regret-storage × roots 2×2.
- *Continuation to 1,140 minutes:* the 4,096-root refit bottomed at **0.0029 (15.2k iterations)** and rose to **0.0047 by 20.9k**, while the table kept improving. An O4 refit of `exact4096`'s final checkpoint (31.5k iterations) is still 1.24× exact, so the rise is in the regret network's iterates, not the averaging. A fresh 40k fit on the same checkpoint was 2.30×.

**[Part A / B / C: average-fit schedules, root schedules, regret-fit noise](18_claim/2026-10-01_10-25-57_18_claim_average_fit_traversal_schedule_regret_noise.md)**
- **A (finished, written up):** ten refit recipes on the three `exact4096` checkpoints.
  - **Distilling the exact average table reaches 1.01–1.04× exact;** every reservoir fit ends at about 1.1–1.2×. The residual gap is the reservoir's data, not the fit.
  - O4, warm with fresh Adam, fresh 40k and fresh 80k are tied within seed noise. Shorter warm anneals are slightly worse at the earliest checkpoint only. Keep O4.
  - The stale-Adam explanation was rejected: a reset optimizer still degraded at a constant learning rate of 1e-3.
- **B (complete, 2 October):** ten network-free tabular runs, each for 540 measured minutes, with exact averages.
  - At matched total roots, all constant K agree within about 15%. Higher K wins at equal time because averaging has a fixed per-iteration cost.
  - Dropping K from 7,680 to 512 took the average from 0.00168 to 0.00301 in 505 iterations, and it then rejoined the constant-512 curve. The 512→7,680 ramp was best per root.
  - **Continuation to 1,140 minutes:** no floor. Every constant arm still falls at about −0.5 (K=256 reached 0.0036). Constant arms still collapse by total roots. The ramp, continued from 7,680 to 32,768, is best by every measure: **0.00071**, 1.15–1.3× better per root than any constant K.
  - **Follow-up with O4 averaging (complete, 1,200 min):**
    - The ramp wins clearly (1.4–2.2× per root over any constant K).
    - **An 8M reservoir beats 2M in 39 of 41 late snapshots (median 0.79×).** The completed ramp8m run reached **0.00029145 at 885 minutes**, the best recorded ordinary 18-claim score (tabular regrets, neural O4 average). The earlier 0.000345 was an intermediate result.
    - With O4, constant K no longer orders by time, and very small or very large K are worse per root.
    - O4 is about 1.2× exact with 2M, and roughly matches exact with 8M.
- **C (crashed at 150 minutes, about 9k iterations):** the four arms crashed when the disk filled, and have not been resumed.
  - Regret-fit batch 8,192 and per-update annealing were within noise of the baseline (refit 0.0039–0.0048 against 0.0043–0.0044 at 5–7k iterations).
  - A lower learning rate (3e-4) was worse throughout.
  - All eight audits finished. At heavily visited sets the network adds about 30% to each update's error on top of sampling noise. At unvisited sets it moves the policy by a third to a half of a true step; for player 2 these moves are unrelated to the correct update.

**[Long-run averaging check](18_claim/2026-10-02_12-29-46_18_claim_average_fit_long_run_check.md)**
- *What:* O4 (three seeds) and a fresh 40k fit on `exact4096`'s final checkpoint (31.5k iterations).
- *Found:* **O4 is 1.17–1.32× exact (mean 1.24)**, the same as at 1–4k iterations, so the neural late rise is not the averaging. **A fresh fit is 2.30×** (1.09–1.22× in Part A): in long runs the 2M reservoir alone is not enough, and O4 relies on its warm start from the online network. Chaining each refit from the previous one instead was no better: 1.55× at 31.5k iterations.

## Phase 6: why the regret network trails the table (complete, 2–5 October)

**[Bootstrapped versus teacher-forced regret networks (N/T)](18_claim/2026-10-02_13-54-39_18_claim_regret_bootstrap_vs_teacher_forced.md)**
- *What:* two neural runs with exact averages, identical except for the fit target: the network's own output plus the increment (N, as now), or the true cumulative regret from a shadow table (T). Both keep the shadow table to measure accumulated error over time. Both run concurrently on the GPU to 24,000 iterations, with exact evaluations every fixed number of iterations (at least 5 minutes apart).
- *Decides:* whether bootstrapping (errors that are never corrected) causes the 1.6× gap and the late rise.
- *Found (5 October):* no.
  - Teacher forcing was worse: 1.5× N at 24k iterations, 2.4× early.
  - N with an exact average didn't turn up late: 0.0028 at 24k, its best value. It is slowing, though, and its gap to the table widened to 2.6×.
  - N's network drifts far from its true regrets, yet its average is better than T's.
  - Keep bootstrapping. The late rise in the CPU run is unexplained again.

**[Regret-table distillation](18_claim/2026-10-02_13-54-40_18_claim_regret_table_distillation.md)**
- *What:* fit fresh regret networks offline to `exact4096`'s regret tables at 908, 1,424, 3,988 and 31,538 iterations. Variants: raw regrets or policy targets; visit-weighted or mixed sampling; 512×512 or 1,024×3.
- *Decides:* whether the network can hold the table at all, including late in training, and how large it must be at 30 claims.
- *Found:* capacity is fine. With policy targets (P-visit), every set visited at least 0.1 times per iteration is matched exactly, even late. Raw-regret MSE was a large part of the failure (late: 31× and 16.5× against 4.65×). Rarely visited sets stay poorly fitted under every objective. Concluded; normalised regret targets are the first fix to try if the regret network limits 30 claims.

## Phase 7: towards 30 claims (complete, 3–4 October)

**[Approximate best-response calibration](18_claim/2026-10-03_03-16-56_18_claim_approximate_best_response_calibration.md)**
- *What:* LBR, depth-limited expectimax with exact beliefs and exact enumeration, MCTS, and the existing fitted-return responder. Each is run on 12 saved 18-claim policies with known exact exploitability (0.001–0.03).
- *Decides:* which evaluator to use at 30 claims, by how much of the exact value it finds, how well it ranks policies, and what it costs. Mostly CPU.
- *Found (first pass):* **depth-limited expectimax with exact beliefs is essentially exact at 18 claims.** d=3, ε=10⁻⁴ recovers 0.99–1.00 on all 12 policies, ranks every pair correctly including ties, and costs about 11 CPU-seconds per policy. d=2, ε=10⁻⁴ recovers 0.92–1.00. LBR finds 64–89% and nothing near equilibrium. Next: lazy opponent queries (costs here relied on dense tables), then a trial at 30 claims.

**[30-claim port and benchmark](30_claim/2026-10-03_03-16-57_30_claim_port_and_benchmark.md)**
- *What:* port the settled recipe to a 30-claim spec on the GPU. Measure per-iteration cost, records per iteration and memory across K and network width, and run a 60-minute smoke run.
- *Decides:* the configuration of the first real 30-claim run. Superseded by the plan below, which includes its benchmarks.

**[30-claim first run](30_claim/2026-10-03_05-12-43_30_claim_first_run.md)** (complete, 4 October)
- *What:* the settled recipe on `r5_s4_h3_hp2ptq_ss` for 24 measured hours, on the GPU. Two concurrent arms differ only in regret network width (512×512 against 2048×2048). K ramps from 1,024 up to 16k or 32k, with hourly O4 snapshots. It starts with a benchmark, an 18-claim regression run with exact evaluation, and a smoke run.
- *Evaluated by:* depth-limited expectimax (lazy queries) on every snapshot, deeper on some, plus June's fitted-return responder on the final snapshots and the same expectimax screen on June's policies.
- *Results (complete, 1,440 min; precise depth-2 screen ±0.005):*
  - **Both arms clearly beat June** (0.034 and 0.040 against 0.057–0.069 at 60 min). Part of that may be O4 averaging.
  - **W512 stalls** at about 0.025 after about 12 hours.
  - **W2048 (regret width) keeps improving** to about 0.019 and is significantly better from 1,140 min, with 65% of the roots. Its late gain is all in the second-seat strategy.
  - **The final fitted-return BR found nothing** (estimates below zero), so it is no longer a usable gauge.

**[Precise 30-claim checkpoint BR screen](30_claim/2026-10-03_17-30-00_30_claim_precise_checkpoint_br.md)** (complete for the first run, 4 October)
- *Why:* the initial 2,000-game depth-two estimates had roughly ±0.044 uncertainty and could not distinguish policies.
- *What:* independent CPU shards re-evaluate saved policies with exact responder-hand weighting, terminal opponent-hand averaging, common random inputs, and paired confidence intervals. Routine depth-three/four screens have stopped.

**[30-claim RTX 5090 current run](30_claim/2026-10-06_16-30-00_30_claim_rtx5090_current_run.md)** (running; early comparison)
- *What:* compare the new 5090 O4 snapshots against the completed W512/W2048 run and June's 60-minute policies, by both measured training time and iteration count.
- *Early result:* the first four completed snapshots improve from 0.0277 at 30 minutes to 0.0199 at 120 minutes. The 150-minute evaluation was partial when captured (47/60 shards), so it remains provisional.

## Phase 8: what limits the neural recipe, and fixing it (5 October)

**[Neural recipe ablations: features, player roots, exact call averaging](18_claim/2026-10-05_03-05-34_18_claim_neural_recipe_ablations.md)**
- *What:* four fully neural arms (bootstrapped regret network, K ramped by iteration, 8M reservoirs, O4 averaging), scored by exact exploitability split by seat:
  - **C:** control;
  - **F:** the regret and average networks also receive, for each claim, the probability that it is true given my hand;
  - **P:** player 1 gets 0.6K roots and player 2 gets 3K, equalising regret records at the same total work;
  - **O:** each call is scored by its exact expectation over the opponent's possible hands given its actions, not 0/1 from one sampled hand (about 1.5× per iteration).
- *Decides:* whether features, rebalanced roots and call averaging go into the next 24-hour 30-claim run.
- *Status:* complete. C, F and P ran 20,000 iterations; O stopped at 17,500.
- *Found (O4, ×10⁻³):*
  - **C** best 2.07 (16k), rising to 2.40 at 20k through player 2;
  - **O** best 2.00, flat from 12k: strong early (0.6–0.7× C), fading late;
  - **P** best 1.56 at 18k (about 0.8× C), mostly a player-2 gain, but player 2 still rose late (0.75 → 1.54 from 16k to 20k);
  - **F** best 1.92; about 0.85× C over the last five snapshots.

**[Average-network width and features (C\*)](18_claim/2026-10-05_05-00-00_18_claim_average_network_width_and_features.md)**
- *What:* the ablations' control recipe, run again with five average networks trained side by side on the same data:
  - 256×256, with and without the claim-probability features;
  - 512×512, with and without them;
  - 1,024×1,024.
- *How:* each averager gets its own warm O4 refit. A fresh offline fit would have been simpler, but fresh fits fail on long runs.
- *Decides:* the averager's width and inputs for the next 30-claim run, and the averager's share of any feature gain in the ablations.
- *Status:* **not run.**

**[Regret-fit probe](18_claim/2026-10-05_11-20-00_18_claim_regret_fit_probe.md)** (complete, 5 October)
- *What:* one iteration's regret fit, rerun from arm O's checkpoint with 0–384 steps and learning rates `1e-3` to `3e-5`. CPU only.
- *Signed follow-up:* compares each fit with the update a perfect table would make in expectation, computed exactly. The exact advantages were validated against sampled increments (correlation 0.997 or higher).
- *Found:*
  - the current fit (24 steps at `1e-3`) moves both players **away** from that update, at visited and unvisited sets;
  - at `1e-4` and below, player 1 generalises well, closing a third to a half of the way at unvisited sets;
  - player 2 moves away at unvisited sets in every setting, least at low learning rates with few steps.
- *Implies:* a regret learning rate decaying to about `1e-4` by iteration 15,000, and a player-2 generalisation problem.

**[Is the late player-2 rise saveable? (C continued at a lower regret learning rate)](18_claim/2026-10-05_14-00-00_18_claim_c_continuation_low_regret_lr.md)**
- *Why:* in C and O, the exploitability due to player 2's strategy turned up late, 0.93 → 1.42 × 10⁻³ in C from 16k to 20k iterations. The probe shows player 2's fits moving its unvisited sets the wrong way at `1e-3`.
- *What:* two 4,000-iteration continuations from C's 20k checkpoint, with the regret learning rate at `1e-4` against `1e-3`, with one checkpoint per fork at 22,000.
- *Decides:* whether lowering the step size reverses the rise, which supports the L1 arm and a learning-rate decay in the 30-claim recipe.
- *Status:* complete (24,000 iterations).
- *Found:* the lower rate improved the **current** policy at every snapshot (0.0164 against 0.0245 at 24k), but the **O4 average got worse** (0.00262 against 0.00235), through player 2. Player 1's average improved. A sudden late drop disturbs the average; the schedule runs below decay from the start instead.

**[Fixed regret learning-rate schedules on O's recipe](18_claim/2026-10-05_17-00-00_18_claim_o_regret_lr_schedules.md)** (complete, 6 October)
- *What:* O's recipe from scratch, with the regret learning rate at `1e-3` until iteration 1,000, then decaying like t^−½ (**O_sqrt**) or like 1/t floored at `1e-4` (**O_inverse**). To 17,500 iterations, against O.
- *Found:*
  - **O_inverse is 0.45× O late, with no late rise.** Both players improve, player 2 most.
  - **Its best, 0.000881 at 17,000 iterations,** matched `exact4096`'s table per sample; the combined arm has since done slightly better.
  - O_sqrt is 0.58× O.
  - **O_inverse flattens after reaching its `1e-4` floor at iteration 10,000.** By 130M roots it is 1.5× the best table run. A lower floor or the adaptive controller is next.

**[Combining call averaging, inverse decay and rebalanced roots](18_claim/2026-10-05_18-00-00_18_claim_combined_neural_recipe.md)** (paused at 17,697 iterations, 6 October)
- *What:* O_inverse plus P's rebalanced roots (player 1 at 0.6K, player 2 at 3K), traversal batch 2,048, to 20,000 iterations, against O_inverse.
- *Found:*
  - **0.83–0.95× O_inverse at equal traversal work** (claim edges). Rebalancing draws 1.8× the roots but only 1.02× the edges, so roots are not its cost.
  - **Best 0.000826 at 16,500 iterations**, then the best fully neural policy (re-checked exactly); superseded by adaptive-A's 0.00070785 below.
  - The gain is all in **player 1's** strategy; player 2's is level despite three times the regret records. P's large gain over C came mostly from damping player 2's late rise, which the decay already removes.
  - It flattens late like O_inverse: rebalancing does not fix the learning-rate floor.

**[Recipe efficiency pilots](18_claim/2026-10-05_22-00-00_18_and_30_claim_recipe_efficiency_pilots.md)** (complete, 6 October)
- *Found:*
  - **packing strategy records** takes 49 bytes per record at 18 claims and 75 at 30, against 187 and 299;
  - splitting the network's first layer saves nothing;
  - **batch 2,048 is about 20% faster at 18 claims**;
  - **at 30 claims, call averaging costs about 20× per iteration** (18 s against 0.9 s at 512 roots). It needs deduplicated history queries before any 30-claim use.

**[Adaptive regret-LR controller, Stage 1 results](18_claim/2026-10-12_10-00-00_18_claim_adaptive_regret_lr_controller.md)** (complete, 12 October)

- Adaptive O_inverse_P reached **0.00070785 exact O4 exploitability at 17,500 updates**, the best recorded fully neural ordinary 18-claim policy; ramp8m's hybrid training remains better overall.
- The final point improves about 15% over the historical fixed schedule, but the last-five mean improves only about 8%; the control's full run used an earlier code/RNG path. This is not a validated transfer to 30/69 claims.
- Policies and evaluations are retained locally; see [best policies](../explainers/best_policies_by_spec.md) for the selected artifact.

**[Regret learning-rate schedule and adaptive step-size control](18_claim/2026-10-05_16-00-00_18_claim_regret_lr_schedule_and_adaptive_control.md)** (original proposal; Stage 1 results above)
- *Idea:* each iteration, measure the change the targets ask for (n) and the change the fit makes (m). Keep m/n in a band fixed from the probe, about 0.7–0.95, by adjusting the regret learning rate. It needs only the regret buffer, so it works at 30 claims.
- *Test 1:* a fresh run of O's recipe with light checkpoints from iteration 250 to 20,000, probed at each. It gives the best learning rate and the needed change over training, and the controller's band.
- *Test 2:* from scratch, constant `1e-3` against a fitted schedule against the controller, by seat and by slope against samples. It would replace the L½/L1 arms.

**[Regret-network ablations](18_claim/2026-10-05_06-00-00_18_claim_regret_network_ablations.md)**
- *Why:* by cumulative roots, the neural runs fall at about roots^−0.32 against the tables' roots^−0.58.
- *What:* on arm O's recipe, one change per arm, each with a decision point at iteration 10,000:
  - **L½ and L1:** learning rates that decay like t^−½ and like 1/t from iteration 1,000;
  - **W:** a 1,024×1,024 network;
  - **R:** a scale-and-direction head.
- *Also, on CPU:* a table twin of arm C, which measures the network's exact cost.
- *Decides:* the regret network for the next 30-claim run.
- *Status:* partly superseded. The learning-rate arms became the schedule run above. W, R and the CPU table twin have **not been run**.

**[Search at play time, 18 claims](18_claim/2026-10-05_04-00-00_18_claim_search_at_play_time.md)**
- *What:* depth-limited nested re-solving on top of a trained policy, with no new training:
  - three modes: unsafe, safe with σ values, and safe with exact best-response values;
  - five base policies, from 0.031 down to 0.00029;
  - exact exploitability of each search player.
- *Also:* checks whether the depth-2 responder measures search players reliably.
- *Pilot on B2 (0.023), 5 October:*
  - unsafe re-solving failed badly: 0.178, while still beating σ head to head;
  - the best-response-value gadget gave 0.0201 (−12.5%), all in player 1's strategy.
- *Next gate:* the gadget on the other bases; carried-forward values (the only mode feasible at 30 claims); then depth 4 and multi-valued leaves.
- *Status:* pilots done; the next gate is **not yet run**.

**[Search at play time, 30 claims](30_claim/2026-10-05_04-00-01_30_claim_search_at_play_time.md)**
- *What:* the same on W2048-1140 (0.017) and W512-1440, with a learned leaf value network and on-demand re-solving inside the batched depth-2 responder.
- *Measured by:* precise screens paired with the base policies.
- *Status:* **not run**; it waits on the 18-claim gate.

**[30 claims: readiness for the next run](30_claim/2026-10-06_11-00-00_30_claim_readiness_call_averaging_width_exact_br.md)** (proposal, 6 October)
- *Call averaging:* its 20× cost at 30 claims is arithmetic (35 opponent hands per opponent decision on the 2048-wide network). Deduplicating histories saves only 1.5× at 30 claims and does not scale. **The next run goes without it.** An 18-claim **C_inverse_P** arm (the combined recipe without call averaging) measures what that costs.
- *Machine and width:* the 2048-wide forward passes are most of the 30-claim cost, and about 120 CPU cores sit idle. A profile and a width distillation probe on the W2048 checkpoint come first, then a W1024-against-W2048 pilot if the probe passes.
- *Exploitability:* an exact best response at 30 claims (2³⁰ histories × 35 hands) looks feasible if streamed, at roughly an hour on the GPU or a few hours on the CPU, with certified pruning. Validate it at 18 claims first.

## Earlier next steps (5 October, evening; historical)

**The recipe so far** ([details](../explainers/neural_recipe_lessons_and_30_claim_plan.md)):
- bootstrapped cumulative conditional regrets, aggregate then clip;
- **a regret learning rate decaying from iteration 1,000**;
- **exact call averaging**;
- K ramped up, never decreased;
- **rebalanced player roots**;
- online averaging plus O4 with large reservoirs;
- CFR+ with linear averaging.

These have been tested separately, not together.

1. **18 claims:** the combined arm (paused) gained about 10% over O_inverse at equal work. Next, **a lower learning-rate floor or the adaptive controller**, since both flatten once the rate stops falling, and **C_inverse_P** (the combined recipe without call averaging), which decides whether call averaging is needed.
2. **18 claims, adaptive controller:** keep the fit's movement at 0.7–0.95× the change the targets ask for. Needed because a schedule in iterations won't transfer to 30 claims. Log n, m and e per iteration in every run from now on.
3. **Infrastructure (Codex):**
   - packed CPU reservoirs (about 47 bytes per record), enabling 20–40M records per player and 4× smaller checkpoints;
   - larger traversal batches, since traversal is launch-bound.
4. **30-claim pilot, 2–3 hours:**
   - no call averaging (about 20× per iteration at 30 claims; deduplication does not scale). **C_inverse_P** at 18 claims measures what dropping it costs ([readiness plan](30_claim/2026-10-06_11-00-00_30_claim_readiness_call_averaging_width_exact_br.md));
   - a profile and a width distillation probe on the W2048 checkpoint, and the streamed exact best response;
   - n and m at constant `1e-3`, to place the decay;
   - the player-1/player-2 record ratio;
   - memory with packed reservoirs.
5. **The next 24-hour 30-claim run** with the combined recipe, scored by precise depth-2 screens against the first run's W2048, split by seat.
6. **Lower priority:**
   - average-network width (C\*);
   - W and R of the regret-network ablations;
   - the next gate of search at play time;
   - better leaf values for the best responder ([better best responses](../explainers/better_best_responses.md)).
