# Liar's Poker solver: documentation

Start here. **Updated 5 October 2026.**

| If you want… | Go to |
| --- | --- |
| **The best policy for any spec**, with its path, exact exploitability and how it was made | [Best policies by spec](explainers/best_policies_by_spec.md) |
| **The current neural CFR+ recipe**: what each component does, why it is there, and the plan for 30 claims | [What moved the neural recipe, and a 30-claim plan](explainers/neural_recipe_lessons_and_30_claim_plan.md) |
| **Every experiment**: what it tested, what it found, current beliefs and next steps | [Experiment index](experiments/README.md) |
| **Background notes and proposals**: how the methods work, evaluation, search at play time | [Explainer index](explainers/README.md) |
| How sampled and neural runs compare with exact CFR+ on the 18-claim spec | [Exact reference comparison](explainers/claim_exact_reference_comparison.md) |
| How to run experiments on the remote GPU | [Remote experiments](../REMOTE_EXPERIMENTS.md) |

## Layout

- [`experiments/`](experiments/): one report per experiment, in [`18_claim/`](experiments/18_claim/) and [`30_claim/`](experiments/30_claim/). The [index](experiments/README.md) is a running log ordered by phase.
- [`explainers/`](explainers/): background notes, recipes, plans and proposals that aren't tied to a single run, with their own [index](explainers/README.md).
- [`data/`](data/): small extracts of run logs used by the figures (evaluations and thinned training logs).
- [`figures/`](figures/): figures used in the reports, each with a generating script in [`../scripts/`](../scripts/).

Policies and checkpoints live in `artifacts/` (not tracked by git) locally, and on the VM. Paths are given in the reports and in the best-policies index.

## Conventions

- **Exploitability** is the exact best responder's win rate moving first, plus its win rate moving second, minus 1 (0 at equilibrium; NashConv/2 for ±1 payoffs). Where exact evaluation is impossible (30 and 69 claims), numbers are lower bounds from depth-limited best responses.
- **Spec names**, for example `r4_s4_h2_hp2pt_ss`: ranks, suits, hand size, then the claim kinds (`h` rank-high, `p` pair, `2p` two pair, `t` trips, `fh` full house, `q` quads), with `ss` for suit symmetry. The "18-claim spec" is `r4_s4_h2_hp2pt_ss`, and the "30-claim spec" is `r5_s4_h3_hp2ptq_ss`.
- Almost every run uses one seed (17). Treat small differences as unresolved unless they persist across snapshots.
