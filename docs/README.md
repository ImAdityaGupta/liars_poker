# Liar's Poker solver: documentation

Start here. **30-claim scaling links updated 11 October 2026.**

| If you want… | Go to |
| --- | --- |
| **The best policy for any spec**, with its path, exact exploitability and how it was made | [Best policies by spec](explainers/best_policies_by_spec.md) |
| **The current neural CFR+ recipe**: what each component does, why it is there, and the plan for 30 claims | [What moved the neural recipe, and a 30-claim plan](explainers/neural_recipe_lessons_and_30_claim_plan.md) |
| **Every experiment**: what it tested, what it found, current beliefs and next steps | [Experiment index](experiments/README.md) |
| **Background notes and proposals**: how the methods work, evaluation, search at play time | [Explainer index](explainers/README.md) |
| How sampled and neural runs compare with exact CFR+ on the 18-claim spec | [Exact reference comparison](explainers/claim_exact_reference_comparison.md) |
| How partial-expansion 30-claim runs compare by roots and claim-edge work | [30-claim recursive-Q work comparison](explainers/30_claim_recursive_q_work_comparison.md) |
| What to test next at 69 claims, with cheap matches to reject weak candidates | [69-claim compute allocation screen](experiments/69_claim/2026-10-13_14-45-41_69_claim_compute_allocation_screen.md) |
| How to run experiments on the remote GPU | [Remote experiments](../REMOTE_EXPERIMENTS.md) |

## Layout

- [`experiments/`](experiments/): reports in [`18_claim/`](experiments/18_claim/), [`30_claim/`](experiments/30_claim/) and [`69_claim/`](experiments/69_claim/). The [index](experiments/README.md) is a running log ordered by phase.
- [`explainers/`](explainers/): background notes, recipes, plans and proposals that aren't tied to a single run, with their own [index](explainers/README.md).
- [`data/`](data/): small extracts of run logs used by the figures (evaluations and thinned training logs).
- [`figures/`](figures/): figures used in the reports, each with a generating script in [`../scripts/`](../scripts/).

Policies and checkpoints live in `artifacts/` (not tracked by git) locally, and on the VM. Paths are given in the reports and in the best-policies index.

## Conventions

- **Exploitability** is the exact best responder's win rate moving first, plus its win rate moving second, minus 1 (0 at equilibrium; NashConv/2 for ±1 payoffs). Exact evaluation was completed for one selected 30-claim policy; most other 30-claim scores and the 69-claim scores are lower bounds from approximate best responses.
- **Spec names**, for example `r4_s4_h2_hp2pt_ss`: ranks, suits, hand size, then the claim kinds (`h` rank-high, `p` pair, `2p` two pair, `t` trips, `fh` full house, `q` quads), with `ss` for suit symmetry. The "18-claim spec" is `r4_s4_h2_hp2pt_ss`, and the "30-claim spec" is `r5_s4_h3_hp2ptq_ss`.
- Almost every run uses one seed (17). Treat small differences as unresolved unless they persist across snapshots.
