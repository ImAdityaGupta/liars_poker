# Six-rank 5v5: how the solver changed, and what we learned

**Codex retrospective, updated 1 December 2026.** This is an assistant-authored synthesis of the experiment records. Sections 1–9 and their figures retain the **29 November, 01:31 UTC** evidence snapshot. Sections 10–11 add the six-ply engineering, completed frontier-refitting study and reference matches. The production status below was checked read-only at **1 December, 18:21 UTC**. The original personal progress diary is preserved in [progress_report.txt](../../progress_report.txt).

This game has six ranks, four suits and five cards per player. Its **69 claims** are rank-high, pair, two pair, trips, full house and quads; it has no straights, flushes or EXACT. With suit symmetry there are **246 private rank-count hands per seat**. The earlier flagship **4v4** also had 69 claims, but different hand distributions and only 126 private hands. Their results are not interchangeable.

## Where we ended up

We now have search policies that beat the strong **H152 hybrid** in balanced head-to-head matches. The useful compact references are **G50**, using a single learned continuation matrix per claim, and **2x2_50**, using a richer little continuation game. Their direct match was extremely close in the 29 November snapshot: **2x2_50 wins 50.050% [49.965, 50.134]**. Richer leaves predict search targets better, but have not established better play against G50.

We subsequently made **uniform six-ply plus 10M selected edges** practical on one 5090. Its tested snapshot beats H152 at **51.368% [51.048, 51.688]**, but scores **50.077% [49.925, 50.228]** against 2x2_50. Thus the roughly **53-fold increase in opening edges has not yet demonstrated a head-to-head strength gain over the smaller search reference**. This is an engineering success and a useful diminishing-returns result, not evidence that the larger game is solved. The tested snapshot predates the current production average.

The clearest advances were **explicit CALL versus continuation at the frontier, coherent value/strategy averaging, larger search coverage, and efficient reuse of the opening**. More neural fitting or more CFR iterations alone did not reliably produce the next improvement. We have strong playable references; we do **not** have a certified equilibrium or a uniquely identified optimal opening rule.

![Balanced match results against a common hybrid reference, and precise comparisons of the latest policy](../figures/showdown55_strength_20261129.png)

*Each interval describes sampling uncertainty for that matchup. Training budgets, search costs and sample sizes differ. In particular, G50's H152 comparison has only 32 trajectories per seat; its direct comparison with 2x2_50 has 3,224. The points are not a controlled learning curve. [Frozen numerical evidence](../data/showdown55_retrospective_20261129.json); [full updating matrix](../experiments/showdown_rank6/2026-11-26_06-00-00_all_frozen_policy_matrix.md).*

## 1. The foundations: learn a policy, then improve its opening

The earlier neural CFR+ work supplied two useful lessons. First, a good regret model is not enough: **fitting the average policy properly** mattered enormously. Periodic O4 refits were a major part of making the approach work. Second, traversal volume, regret units, root balancing, learning-rate schedules and efficient batching mattered as much as architectural changes. The eventual D8M recipe produced **B** for 4v4. [Recipe history](69_claim_neural_cfr_plus_recipe_and_lessons.md).

The **M, Q and R** experiments then held later play fixed, built continuation tables against a growing opponent menu, and solved the early decisions tabularly. M improved P1; Q optimized a shallower P2 opening; R gave P2 a second explicit decision. Later **mu/rho** used a learned hybrid suffix S instead of B. These were valuable improvements and diagnostics, but each newly added responder required substantial continuation work and storage.

They also exposed an evaluation trap: a depth-one attacker could choose a poor first move against P2. For example, Q01's P2 score was about **48.28% against direct D1**, but **41.79% against optimized early play followed by its frozen D1**. This was a stronger attack, not a sudden policy regression. Conversely, the extra P2 decision in R materially helped. [Cross-series review](../experiments/69_claim/2026-10-26_06-04-00_69_and_117_claim_research_roadmap.md).

These are mostly **4v4 antecedents**, not 5v5 victories. A later 2v5 meta loop also found gains in some seats, but did not make repeated full continuation construction an obvious scalable default.

## 2. The scalable reference: four early decisions tabular, then neural

For the sixteen ordered six-rank hand-size allocations, the practical starting recipe became a **trainable hybrid**:

- Tabular regrets and reach-weighted average strategies for the first four public decisions: two moves per seat.
- Neural regrets and an average-policy network for later decisions.
- Increasing traversal budgets, periodic O4 refits of the **neural suffix**, batched evaluation and resumable rotating jobs.

The early tables do not use O4. They accumulate their own strategy average directly. Also, an 8M traversal budget means **intended action edges per update**, not eight million independent starting deals.

The fresh 5v5 run started on 1 November and eventually supplied H074 and H152: publications at **74,000 and 152,000 training updates**. It made steady progress, then slowed. A later calibrated D1 panel put H152's gap around **4.9 percentage points**, leaving scope for improvement. It remained a valuable cheap opponent and evaluation control. [Original hybrid recipe and early results](../experiments/showdown_rank6/2026-11-01_17-08-00_5v5_fresh_hybrid.md).

The strength of this route was its persistent training state: more traversal could improve both early and late play. Its limitation was that increasing compute eventually bought modest gains, and limited recipe forks did not reveal an easy escape from the plateau.

## 3. ReBeL-inspired search: learn values of beliefs, solve while playing

The next route replaced a direct policy lookup with **local search from a public belief state (PBS)**. A PBS contains the public history and both players' reach vectors. Deck compatibility turns these into conditional opponent-hand probabilities. The value model predicts two per-hand value vectors, one for each seat; **it does not predict the next PBS**. Search propagates reaches using the players' action probabilities.

Small exact 18-claim tests helped separate three sources of error: leaf-value approximation, insufficient search, and construction of the policy that actually plays. We then moved through 30 claims to 5v5. Production variants tried deeper openings, selective later depth, more local CFR updates, different input representations, analytic baselines and learned residuals. A011 and B005 are important frozen references from these experiments; their identifiers mean **training rounds**, not local CFR update counts.

The representation studies included raw versus transformed reach features, blocker-corrected hand marginals, rank summaries, fixed-seat versus actor-relative outputs, and predicting a correction to CALL or HALF rather than a value from scratch. These were substantive fitting experiments. They did not identify a representation that consistently converted lower prediction error into stronger play across changing training distributions.

In this family, playing a sampled CFR iterate for a block and then handing off beliefs is delicate. The attacker must not see private search randomness. The distribution over iterates must be weighted correctly, and averaging strategies must respect own realization reach. Replacing a committed block halfway through with another solve can change the policy being evaluated. These implementations were **inspired by ReBeL**, not a claim to reproduce its full algorithm and guarantees. [Canonical policy definitions](../experiments/showdown_rank6/2026-11-13_00-44-02_5v5_frozen_pairwise_matrix_and_precision.md).

### What held learning back?

Several concrete problems emerged rather than one universal neural-network failure:

- **Data were not distributed where inference needed them.** One audit found only 2.25% of additional query labels at plies 1–4, despite early frontiers being important. Other collectors exhausted time budgets before labeling many captured ply-four PBSs. Capturing a state is not the same as obtaining its target.
- **Many targets were correlated or bootstrapped.** Thousands of hand values from a few similar public beliefs do not replace diverse, relevant searches.
- **Training and deployment error differed.** A cold representation could fit saved targets much better and still play worse. Lower held-out RMSE alone was not a policy-selection criterion.
- **The leaf update itself could be wrong for the model.** The half-mixture example below was a particularly consequential case.

Stronger local searches and more relevant ordinary-search labels were useful directions. But the available runs did not establish that simply repeating more rounds would reliably surpass the hybrid. [Numerics and supervision audit](../experiments/showdown_rank6/2026-11-14_14-56-03_pbs_numerical_audit_terminal_solves_and_supervision.md), [half-mixture data review](../experiments/showdown_rank6/2026-11-15_11-50-00_5v5_half_mixture_overnight_review.md).

## 4. Cheap analytic leaves were surprisingly competitive

We tested CALL leaves and **HALF0**: half the value of immediate CALL, half the value of the actor's best legal action assuming the opponent then calls. The latter uses the current ranges and the actor's own hand; it is not a clairvoyant choice using the opponent's actual cards. Neither baseline needs repeated learning rounds. A neural residual on top does.

An important correction changed the interpretation of the early tests. Our modified linear-CFR-AVG update extrapolated changes in leaf values. Small changes in beliefs could switch a continuation action and cause large jumps in the opponent's individual hand values. More iterations could amplify this problem.

Using the explicit baseline continuation policy and **reweighting it exactly under current reaches** moved P2's measured win rate against H152 from **39.54% to 50.40%**, without learning a new baseline. The available matched sample was small, but the effect was large and agreed with explicit-game checks. This was a solver issue; it did not prove that every neural run had the same defect. [Diagnosis and correction](../experiments/showdown_rank6/2026-11-15_23-21-58_5v5_call_teacher_learning.md).

Corrected cheap leaves produced respectable fixed-opponent results. However, N006's learned correction did not clearly improve on HALF0, and a more adversarial test found a substantial P1 weakness. Good scores against H152 were therefore insufficient evidence of low exploitability. [N006 attacker and belief mismatch](../experiments/showdown_rank6/2026-11-18_15-00-00_n006_d1_behavior_and_range_mismatch.md).

## 5. Growing search and a small game at the frontier

An intermediate **grow–solve–grow (GSG)** policy already combined broad initial coverage, selected deeper branches and cheap leaves. It scored well against H152, yet adversarial handoffs exposed serious range mismatch. On six deliberately selected bad positions, actual attacker beliefs made CALL worth about 97%, while the carried beliefs valued it near 30%. This was a diagnosis on selected failures, not a typical-game statistic. More local iterations at those beliefs did not repair the missing information. [Handoff investigation](../experiments/showdown_rank6/2026-11-20_04-20-00_gsg_handoff_repair.md).

Private-hand compression offered another useful direction: discard a measured tiny amount of **modeled joint deal mass**, solve on smaller hand supports, and bound the conditional error. A concentrated PBS with 21 raises left could be solved to termination with 33/16 retained hands in about 140 seconds. That conditional certificate does not protect against an opponent whose true range differs from the modeled PBS. It remains a scaling tool, not a reason to ignore off-policy hands. [Compression and terminal-solve measurements](../experiments/showdown_rank6/2026-11-18_04-15-00_handoff_depth_and_branch_selection.md#measured-compressed-complete-tail-solves).

The later SoG-inspired route made the played policy a **deterministic behavioral average**, grew the public search tree, and used an opponent exit/enter gadget at subsequent solves. This made local policy queries easier to define than a hidden population of sampled search policies. The first neural version still collected too little diverse data in tiny batches; fitting was cheap compared with generating labels. [Initial implementation and results](../experiments/showdown_rank6/2026-11-20_23-40-00_sog_growing_resolver.md).

The useful change was to treat a search leaf as a **small strategic game**:

```mermaid
flowchart LR
    P[Public history and both reaches] --> S[CFR+ on an explicit public tree]
    S --> C[CALL: exact payoff]
    S --> M[CONTINUE: learned payoff matrix]
    C --> A[Average the choices with the rest of the strategy]
    M --> A
    A --> E[Execute saved decisions until the frontier]
    E --> R[New local solve with carried reaches and gadget]
```

There is one actor-relative **246 × 246 matrix M per latest claim**. Impossible deals have zero weight. Both seats' values come from the same payoff model, contracted with the appropriate conditional ranges. This gives structural consistency that independently predicted value vectors do not automatically provide.

M is learned from larger searches' **two conditional value vectors: up to 492 numbers per PBS**. These are projections of a hand-pair payoff model, not 60,516 observed outcomes per example. M is shared across histories and ranges; many different PBSs are needed to constrain it. The teacher itself uses approximate frontier values, so this is bootstrapping rather than a full-game oracle.

Crucially, **M is an option alongside CALL**, not a universally accurate continuation table. Where the fitted model expects CALL to be selected, M can be weakly identified. Removing CALL from that same fitted model caused a huge collapse; that ablation does not prove an independently trained mandatory-value architecture can never work. A generic zero-valued continuation option was also weaker, so useful learned payoff structure matters too. [Worked M explainer](learned_continuation_matrix_and_call.md), [matched ablations](../experiments/showdown_rank6/2026-11-23_17-23-00_matrix_call_hypotheses.md).

A second concrete correction was to **project fitted M into the payoff range used in search**. Earlier fitting optimized raw values that deployment clipped, making fit scores misleading. [Fitting audit](../experiments/showdown_rank6/2026-11-22_20-22-37_coherent_continuation_fitting_review.md).

## 6. Where more compute helped—and where it did not

The candidate studies separated opening coverage, later coverage and solve length:

| Reference | Opening | Later search / purpose |
|---|---|---|
| C1 | Two plies plus about 256k selected edges | Early small-tree reference |
| C2 | Uniform four plies, about 1.02M edges | Broad coverage |
| C3 | C1 opening | Larger 64k later expansions |
| C4 | Uniform four plies plus about 1M selected edges | About 2.07M opening edges |
| C5 | C1-sized opening, more grow/solve stages | Refresh selection more often |
| G0 / G50 / G100 | Same refitted-M, 3.12M-edge, 4,096-update opening | 64k later expansion, 1,024 updates; different gadget mixing |
| 2x2_50 | Richer leaf game; 3.12M edges, 8,192 updates | G50-style handoff and later budget |

These policies commit to the stored plan until its frontier. A four-ply opening covers the first two decisions of each seat; it is not immediately replaced at the player's second move. **G100 is not the older original-M 8,192-update policy.** [Candidate definitions](../experiments/showdown_rank6/2026-11-24_03-35-00_five_frozen_matrix_search_candidates.md), [gadget variants](../experiments/showdown_rank6/2026-11-25_23-35-00_gadget_regularization_and_range_conditioned_m.md).

The gadget offers each opponent hand an exit value inherited from the parent solution or entry into the new solve. G100 uses that ordinary gadget; G0 uses forced entry under the reference range; G50 mixes the two equally. This is a way to trade protection against conservatism at the boundary. Approximate parent values and a forced-entry component do **not** provide a full-game safety theorem. G0's strong H152 matchup coexists with weaknesses against some minimum-raise attacks.

Larger trees improved several comparisons, but more edges were not automatically better against every attack. Equal-edge adaptive expansion did not clearly separate from uniform four-ply coverage. The later default allocates expansion using **50% ordinary reach, 25% P1-deviation reach and 25% P2-deviation reach**; this remains a reasonable heuristic, not an established optimum.

More CFR updates solve the chosen surrogate game more accurately. They need not repair its continuation assumptions. On the large original-M opening, doubling 4,096 to 8,192 updates reduced the **local** gap from roughly 0.050 to 0.017 percentage points, without establishing a comparable whole-game gain. Minimum-raise attackers continued to expose later weaknesses. [Large-opening results](../experiments/showdown_rank6/2026-11-25_07-30-00_large_opening_overnight.md).

![Local convergence improves while whole-game attack scores remain uncertain](../figures/showdown55_convergence_20261129.png)

*The left panel measures the modeled opening; the right measures actual games with later resolving. Their scales must not be merged into a single exploitability curve. Paired comparisons in the source report also found no resolved combined-gap improvement.*

Engineering made these experiments practical: grouping legal-action counts, removing padded work, fused kernels and CUDA graphs yielded about **10× faster updates at 1M edges and 14.8× at 2M** in matched implementation probes. A 3.12M-edge tree then fit one 5090. Those are solver timings, not end-to-end speedups including growth and evaluation. [Measured optimization](../experiments/showdown_rank6/2026-11-25_05-50-00_large_tree_solver_optimization.md).

The small 18-claim persistent-growth test also showed that we can retain compatible regrets after growth while publishing a fresh average. Keeping the historical average initially lagged because it included many weak policies from the small tree; continuing eventually diluted them. This supports a persistent implementation, but does not validate every larger-game growth schedule. [Exact testbed](../experiments/18_claim/2026-11-25_00-00-00_persistent_growing_cfr.md).

## 7. Better continuations: one M, range-conditioned models, or multiple choices?

We tried frozen-policy matrices, last-claim-only approximations, low-rank models, range-conditioned corrections and mixtures of matrices. Several improved prediction error without improving the resulting policy. Solving a last-claim abstraction more accurately also did not guarantee a better leaf for the full-history game.

The current **2×2 continuation game** is more structured. The actor chooses CALL or continuation A/B; the opponent chooses X/Y **without observing A/B**. Four matrices specify the continuation payoffs. Their strategic choices respond to the ranges inside CFR. This is different from selecting a matrix with a learned gate and freezing it for the whole solve.

Training expanded from a promising one-history study to 65 claims and tens of thousands of labeled PBSs, including many perturbed ranges. In the initial broad comparison, the 2×2 model reduced validation error by about **12.5%** and error on separate unperturbed ranges by **11.5%**. But those real-range errors were about 70% larger than the perturbed-validation errors. Better coverage remains important. [Architecture and data study](../experiments/showdown_rank6/2026-11-26_23-00-00_whole_policy_continuation_games.md).

The combined 2x2_50 candidate used the richer bank, a large opening and G50's handoff. It beats H152 and A011 in the available fixed matchups, but is almost tied with G50 and G0. Thus **greater representational capacity is demonstrated; a strength improvement over the best single-M reference is not**. [Final candidate and engineering](../experiments/showdown_rank6/2026-11-27_04-40-00_final_continuation_g50_candidate.md).

## 8. Evaluation became part of the research problem

Three quantities must stay separate:

| Measurement | What it answers | What it does not establish |
|---|---|---|
| Balanced fixed-policy win rate | Which policy wins this matchup, averaging the two seats? | Global strength or exploitability ordering |
| Own-D1 / minimum-raise-then-D1 gap | What weaknesses does this specified attacker discover? | A tight bound on all possible attacks |
| Local CFR residual | How well did we solve this tree and leaf model? | Accuracy of the leaf model or whole-game equilibrium |

The reported attacker gap is **100% − P1 win% − P2 win%**. Either seat need not be worth exactly 50% at equilibrium. A weak restricted attacker can produce a zero or negative gap without proving equilibrium. For hidden-search policies, revealing the sampled iterate would instead give the attacker information it is not entitled to have.

Optimizing against the whole opening was informative but could be expensive and surprisingly weak when its continuation model was poor. Minimum-raise prefixes gave a cheap complementary attack: they deliberately pushed play into later regions. Neither method supplies a universal ordering of the candidates.

We made fixed matches much more precise using exact compatible-hand integration, exact opening termination probabilities, cheap rollout controls and paired seeds. Controls must have a known or separately estimated expectation; they cannot substitute a cheaper policy for the policy actually being scored. The resulting narrow CIs cover **sampling error**, not a weak attacker, missing tail behavior or an incorrect search implementation. [Exact-opening estimator](../experiments/showdown_rank6/2026-11-25_19-00-00_exact_opening_precision.md).

## 9. What can we say about the human opening strategy?

![Opening category shifts and individual popular claims](../figures/showdown55_openings_20261129.png)

The large shift is real: the older original-M opening used **67.4% high cards**, whereas G50 uses **27.2%** and 2x2_50 **26.0%**. However, it predates the 2×2 architecture. The current two references largely agree: about a quarter **6 high**, most remaining mass on **33, 44, 55 and 66**, very little on lower high cards or 11/22.

Even “high-card opening” hides a major difference: the original-M 8k policy put **63.85% of all openings on 1 high / 2 high**, whereas C4 put **44.89% on 6 high**. Similar category totals did not mean similar strategies. [Earlier per-hand opening inspection](../experiments/showdown_rank6/2026-11-25_22-20-00_opening_rules_and_refit_review.md).

This is not simply “announce a pair in your hand.” Both policies open pairs about 70% of the time even with no private pair. A claim concerns **both players' cards**. Nor does their 6-high frequency simply track holding a six. The interaction of ranges, plausible bluffs and future options matters. Ten dealt cards also make a specified pair more likely than eight dealt cards: about **56.3% versus 40.7%** before conditioning on play. Transferring the old 4v4 intuition mechanically is unsafe.

### The opening action-value diagnostic

On 29 November we forced each of the twelve high-card/pair openings for **the same hands**, held G50's response policy fixed, and integrated every compatible deal and saved continuation row. This avoids comparing actions on different selected hand populations.

![Exact known opening contribution and unresolved suffix bounds](../figures/showdown55_action_bounds_20261129.png)

The result is instructive but incomplete. Depending on the forced action, **about 20–70%** of play reaches an uncovered frontier. The exact opening therefore leaves broad full-game value bounds. Almost no hand has a provably best action under those bounds. Assuming CALL there gives a cheap surrogate, not an actual action value for the resolving policy.

Consequently, the evidence supports a **mixed, pair-heavy opening tendency in the current references**, not a unique Nash rule or proven indifference between pairs and 6 high. A full action-value study would need controlled suffix evaluation too. [Diagnostic, timings and preservation record](../experiments/showdown_rank6/2026-11-29_01-00-00_opening_actions_and_reference_preservation.md).

## 10. Uniform six-ply: a working large solver, without a demonstrated strength jump

The new opening contains **154,617,246 uniform-six-ply edges plus 9,999,998 selected edges**, compared with 3,121,387 for 2x2_50. It retains the same frozen 2×2 continuation bank and 50/50 gadget recipe. Play follows the saved average until the frontier; later search still uses 64k extra edges and 1,024 updates. Production is now solving a **fixed tree**: it is neither adding edges nor learning new continuation matrices.

Partitioned GPU work, compact state storage and direct checkpoint recovery made this feasible on a 32 GB 5090. A complete update covers the fixed opening for both players. At the latest read-only check it took about **27.5 seconds**, with **55.1 GiB of accumulated average data**. That establishes feasibility, not cheap scaling to every larger specification. The measured edge ratio is not a measured 53× wall-time or strength ratio. [Engineering history](../experiments/showdown_rank6/2026-11-29_04-20-00_uniform_six_ply_engineering.md), [production recipe](../experiments/showdown_rank6/2026-11-30_04-40-00_fixed_six_ply_production.md).

One consequential storage mistake also belongs in the record: initially, complete deep averages were not retained for direct play, so reconstructing them required expensive replay. We fixed this by storing reach-weighted averages at every depth, including the latent leaf choices. **Regrets were preserved; averaging restarted after update 2,262, with linear weights starting at one.** Checkpoints now contain a directly playable average. Future large solvers need both a recovery path and a deployable-policy path from the outset. [Averaging migration and checks](../experiments/showdown_rank6/2026-11-30_19-50-00_full_tree_online_averaging.md).

### What was actually evaluated?

The frozen **source2580** has 2,580 regret updates but only **318 updates in its new average**, covering 2,263–2,580. It is not the latest production policy and is not an equal-convergence comparison with the 8,192-update 2x2_50 opening.

| Source2580 opponent | Balanced win rate, 95% CI | Interpretation |
|---|---:|---|
| H152 hybrid | **51.368% [51.048, 51.688]** | Stronger in this fixed matchup |
| 2x2_50 | **50.077% [49.925, 50.228]** | No demonstrated gain; this interval excludes a large direct-match advantage |
| Own D1 | **50.383% [50.271, 50.495]** | This restricted attacker is too weak to certify equilibrium proximity |
| Min-raise twice, then own D1 | **51.246% [50.493, 51.998]** | This stress test also fails to establish an advantage for the attacker |

Balanced means the mean of the policy's win rates in the two seats. The fixed-reference panels use 128 residual public trajectories per seat, with exact opening integration, private-hand integration and validated controls. The intervals measure sampling uncertainty. A head-to-head tie does not imply equal exploitability: the policies could share weaknesses. The already strong four-ply references also beat H152, so that win alone does not isolate a six-ply benefit.

![Six-ply source2580 against the hybrid and smaller search reference, with separate seat scores](../figures/pbs_six_frontier_references_20261201.png)

### Less handoff, but still dependent on the continuation model

In 262,144 collected self-play games, **91.56% terminated inside the saved opening**. This substantially limits how often later resolving is needed under that distribution. It does not eliminate the influence of M: CFR evaluates alternative actions and frontier continuations while deciding what to do earlier, including branches rarely played by the final policy. Nor is self-play coverage a bound against an adversary. Exact opening integration covered only about **40% / 58%** of probability in the two min-raise-twice panels, versus about **91% / 99%** against ordinary D1.

The larger opening also became more pair-heavy. At update **4,665**, the deployed average opened **89.80% pairs and 10.05% high cards**, with **9.47% of all openings being six-high**. Compare roughly 74% pairs / 26% high cards in 2x2_50. This strengthens the descriptive pair-heavy tendency, but does not establish a Nash opening frequency. Current-iterate oscillations are also distinct from changes in the played average. [Opening and response anatomy](../experiments/showdown_rank6/2026-12-01_00-20-00_six_ply_spikes_and_policy_anatomy.md).

## 11. Fresh frontier data: better predictions, still no demonstrated policy gain

We used the six-ply source average to collect actual frontier PBSs, split histories before augmentation, and generated **6,411 fresh local-search labels**. Augmentation exchanged ranges only at the **same latest claim**. The teacher used 64k extra edges and 512 updates. Three fits took about 21 minutes; generating the main labels took about 2 hours 47 minutes. This again identifies search/data generation as the expensive part.

The selected matrix bank reduced validation RMSE by **13.9%**, independently tested unseen-history error by **7.7%**, and error at the resulting policy's new frontiers by **5.3%**. However, on those new frontiers the acting-player head improved by only **0.9%, with an interval crossing zero**; most improvement was in the other head. Original-PBS-only fitting was competitive with augmentation. We have evidence that refitting helps prediction, but no evidence that this particular augmentation scheme is the missing ingredient.

A separate branch changed the matrix bank and continued **200 updates**, preserving regrets and averages. Its balanced score against source2580 was **50.068% [49.944, 50.191]**. There was no established improvement against its own min-raise-twice attacker either. The new updates supplied about 62.3% of its linear-average weight, so they meaningfully influenced the policy, although this was not a fully reconverged solve under the new bank. No original-M strength control at update 2,780 was trained; historical telemetry supplies only a behavior control.

![Refitting changes the opening mix at the same update count; this chart does not measure playing strength](../figures/pbs_six_frontier_opening_control_20261201.png)

High-card openings rose to **13.50%**, compared with **9.55%** in historical original-M telemetry at the same update. Most of that increase was in high cards 1–5. Thus a meaningful behavioral change and a genuine prediction improvement can coexist with an unresolved playing-strength change. Possible explanations include decision-insensitive prediction gains, shared teacher bias, incomplete re-equilibration and weaknesses that the current opponents do not expose. This study does not isolate one cause or prove that leaf accuracy alone is the remaining bottleneck. [Full study, numerical results and backups](../experiments/showdown_rank6/2026-12-01_03-45-00_six_ply_frontier_refitting.md).

### Is it time to move on?

**Recommendation: close out this specification with one bounded comparison of a later six-ply average, then move research effort to the agreed larger game.** The completed work establishes strong references and reusable engineering; it does not justify indefinite six-rank tuning or declaring equilibrium solved.

At **18:21 UTC on 1 December**, production was running unchanged at **4,665 / 8,192**, with 2,403 updates in the restarted average and about 632 GiB free. Reaching 8,192 at the observed rate would require roughly **27 more hours of CFR computation**, plus checkpoints. That endpoint need not be a prerequisite for the next scientific decision. A saved current average versus 2x2_50, with the min-raise-twice stress test, would answer the most important remaining comparison more directly. This is a recommendation; this retrospective did not pause, extend or otherwise change training or start any evaluations.

The resulting closeout should preserve the best later six-ply policy and its recipe, alongside G50, 2x2_50 and H152. Carry forward the structured leaves, coherent averaging, commitment to the frontier, measured expansion and exact-prefix scoring. For a larger game, begin with a tractable opening and selective expansion; **uniform six-ply has earned a place as a reference experiment, not automatic status as the default**.

## What is worth carrying forward

1. **Keep the hybrid and frozen search references.** They answer different questions and prevent apparent progress from depending on one opponent.
2. **Keep explicit CALL and a coherent continuation game.** The successful abstraction is richer than a scalar guess, while still cheap enough to solve repeatedly.
3. **Spend compute on coverage as well as convergence.** Extra updates cannot fix a tree whose frontier misrepresents useful continuations.
4. **Treat data generation, reach propagation and deployed averaging as part of the algorithm.** Several of the largest changes came from correcting these, not increasing network size.
5. **Retain skepticism about tight but incomplete metrics.** Current head-to-head ties are well measured; closeness to equilibrium remains less well measured.
6. **Measure marginal returns before scaling a recipe.** Six-ply engineering works, but its extra opening coverage has not yet separated from the smaller reference; improved M prediction has not yet separated in play either.
7. **Preserve a directly playable average as well as resumable regrets.** A fast training checkpoint is insufficient if the resulting policy requires replaying the run to use it.

G50 and 2x2_50 are the preserved current references, with G0/G100 reproducible from the same G50 opening and their handoff settings. The **6.747 GiB laptop backup is verified**, including all decompressed arrays and bit-identical opening rows; [preservation receipt](../data/showdown55_reference_preservation_20261129.json). It contains playable compressed policies, matrices, code and score provenance—not a promise of resumable CFR training. **No eight-rank experiment is launched by this retrospective.** That decision and the larger game's specification remain for discussion.

The December frontier data, fitted banks, scores and code have a separately verified **501 MiB research backup**, plus the final reference-match reports. The large six-ply source checkpoint and playable refit policies remain on the **stopped research VM's retained disk**; they are not included in that small laptop backup. Production remains running. These distinctions matter before retiring any further storage.

### Reading and reproduction

- [Full frozen-policy matrix](../experiments/showdown_rank6/2026-11-26_06-00-00_all_frozen_policy_matrix.md): all retained policies, including older neural and analytic references.
- [Recent seat-specific matchup matrices](../experiments/showdown_rank6/2026-11-26_01-00-00_frozen_policy_matchup_matrices.md): separates P1 and P2 effects.
- [Continuation matrix explained](learned_continuation_matrix_and_call.md): the fitting objective and a small worked example.
- [Six-rank allocation tracker](showdown_rank6_progress.md): the wider suite; its dated entries should not be read as current VM status.
- [Six-ply production and refreshable figures](../experiments/showdown_rank6/2026-11-30_04-40-00_fixed_six_ply_production.md), [frontier-refitting study and final reference matches](../experiments/showdown_rank6/2026-12-01_03-45-00_six_ply_frontier_refitting.md): the December extension.
- [December review evidence](../data/showdown55_six_ply_review_20261201.json): frozen production observation, per-seat scores and source hashes; [diary preservation receipt](../data/progress_report_append_20261201.json).
- [Figure generator](../../scripts/plot_showdown55_retrospective.py), [frozen data with source hashes](../data/showdown55_retrospective_20261129.json). Figures are available as PNG and SVG under `docs/figures/`.
