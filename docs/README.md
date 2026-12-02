# Liar's Poker solver: documentation

Start here. **Navigation updated 29 November 2026.**

| If you want… | Go to |
| --- | --- |
| **Which policy to use**, its files and how its strength was measured | [Best policies by spec](explainers/best_policies_by_spec.md) |
| **Showdown, six ranks**: progress across the 16 ordered hand-size allocations | [Progress tracker](explainers/showdown_rank6_progress.md) |
| **5v5 research history**: hybrid CFR+, belief search, CALL/M leaves, growing trees and current evidence | [Retrospective with graphs](explainers/showdown_rank6_5v5_research_journey.md) |
| **Every experiment**: what it tested, what it found, current beliefs and next steps | [Experiment index](experiments/README.md) |
| **69-claim neural CFR+**: the recipe that produced B and what hit the plateau | [Recipe and lessons](explainers/69_claim_neural_cfr_plus_recipe_and_lessons.md) |
| **69-claim directions**: early tables, learned later play, stronger attacks and the proposed 117-claim game | [Research roadmap](experiments/69_claim/2026-10-26_06-04-00_69_and_117_claim_research_roadmap.md) |
| **4v4 continuation series**: two early decisions with frozen hybrid S later | [Mu (P1)](experiments/69_claim/2026-10-26_20-20-33_69_claim_mu_frozen_hybrid_suffix.md), [rho (P2)](experiments/69_claim/2026-10-26_17-20-00_69_claim_rho_frozen_hybrid_suffix.md) |
| **18e**: the EXACT action and the new ramp8m run | [Rules](explainers/exact_action.md), [experiment and exact evaluation](experiments/18_claim/2026-10-27_00-12-00_18e_ramp8m.md) |
| **Unequal hand sizes**: ordered specs, neural training, evaluation and compatibility | [Asymmetric hand sizes](explainers/asymmetric_hand_sizes.md) |
| **Background notes and proposals**: how the methods work, evaluation, search at play time | [Explainer index](explainers/README.md) |
| The 18/30-claim foundations and method comparisons | [Neural recipe history](explainers/neural_recipe_lessons_and_30_claim_plan.md), [18-claim exact reference](explainers/claim_exact_reference_comparison.md), [30-claim work comparison](explainers/30_claim_recursive_q_work_comparison.md) |
| How to run experiments on the remote GPU | [Remote experiments](../REMOTE_EXPERIMENTS.md) |

## Layout

- [`experiments/`](experiments/): reports in [`18_claim/`](experiments/18_claim/), [`30_claim/`](experiments/30_claim/), [`69_claim/`](experiments/69_claim/) and [`showdown_rank6/`](experiments/showdown_rank6/). The [index](experiments/README.md) is a running log ordered by phase.
- [`explainers/`](explainers/): background notes, recipes, plans and proposals that aren't tied to a single run, with their own [index](explainers/README.md).
- [`data/`](data/): small extracts of run logs used by the figures (evaluations and thinned training logs).
- [`figures/`](figures/): figures used in the reports, each with a generating script in [`../scripts/`](../scripts/).

Policies and checkpoints live in `artifacts/` (not tracked by git) locally, and on the VM. Paths are given in the reports and in the best-policies index.

## Conventions

- **Exact exploitability** is the best responder's win rate moving first plus its win rate moving second minus 1 (NashConv/2 for ±1 payoffs). Available for small games, 18e and one selected 30-claim policy; not for 69 claims.
- **69-claim scores** usually report the named player's win rate against a restricted attacker: higher is better. D1 and optimized early play + frozen D1 are different tests; neither certifies equilibrium. CIs cover sampling noise, not missed exploits.
- **Spec names** encode ranks, suits, hand size and claim families; `ss` means suit symmetry. **18e** adds EXACT to ordinary 18 claims: it wins when the last claim is the highest true configured claim.
- Most training comparisons use one seed. Small differences need matched evaluation and uncertainty, not just the best point on a curve.
