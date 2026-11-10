# PBS18: bounded-search targets instead of early terminal teachers

## Motivation

The [convergence audit](2026-11-03_15-49-25_pbs18_convergence_audit.md) used
expensive terminal solves to supervise early beliefs. Deeper local trees worked
well, but the source of training targets was not scalable. This experiment tests
warm-started bootstrapping: can a frozen learned leaf service plus bounded local
search produce useful targets for the next value network?

The user authorized implementation and autonomous follow-through on 3 November.
The [deployment comparison](2026-11-03_18-00-17_pbs18_search_deployment_comparison.md)
and its receding-search correctness diagnosis finish first on the same PBS GPU.
5v5 continues on its separate GPU. No 30-claim job has been started.

## Recipe

- Ordinary 18-claim game. Full hand likelihood vectors and correlated deal kernel.
- Start from `targeted_depth4/round01/fit/model.pt`, the previous best depth-four
  model (approximately 1.3118% exact full-BR gap under averaged block deployment).
- Four rounds, each with a frozen target model and depth-four local CFR+ searches
  of 256 updates. No target gradients flow through the search or target model.
- Request 128 beliefs per `(latest claim, actor)` group reachable as a neural
  leaf (zero-based last >=3 at depth four): intermediate
  search beliefs, reached policy beliefs, and broad/sparse random supplements.
  Do not spend target-solving work on earlier states the leaf service never sees.
- For early roots: average the search's root hand-value vectors over its linearly
  weighted iterates, using the frozen model at leaves.
- For at most six remaining higher claims: solve through terminal outcomes;
  increase CFR updates until measured gap <=0.05 percentage points or 16,384
  updates. Record achieved gaps explicitly; finite solves are not exact equilibria.
- Centre targets to zero-sum under the PBS and apply a common scale if needed
  to keep signed values within [-1,1]. Report how often scaling was necessary.
- Retain up to 8,192 existing late-game terminal labels and three preceding
  bootstrap batches. **Exclude historical early exact labels from the replay.**
- Fit 5,000 steps with cached features, batch 2,048, initial LR 0.00015 with cosine
  decline; half each minibatch comes from the new round's targets.
- Evaluate whole-game exact gap every 1,000 fitting steps, retaining the incumbent
  if no candidate improves it. Preserve training/validation metrics and rejected
  candidates' scores. This is explicitly small-game model selection, not a
  deployable large-game exact-evaluation procedure.
- Primary policy: averaged depth-four blocks. At completion also evaluate a
  32-private-seed sampled-block mixture and verify both with independent CPU BR.

This is not learning from scratch: the initial model contains information from
the prior supervised experiment. Success would support cheap continued learning,
not prove that bootstrapping alone discovers equilibrium from random weights.
Nor does the average-policy selection inherit ReBeL's safe-search theorem.

## Implementation / efficiency

`scripts/run_pbs18_bootstrap.py` groups roots by latest claim and actor, batches
according to a public-node workspace budget, and evaluates all private hands.
There is no sampled-hand shortcut. Terminal-only targets use the existing fused
GPU solver. Features are precomputed for fitting. Every round saves requests,
targets, model selection, a playable policy, and timing logs. A shared GPU lock
serializes it after the current comparison and diagnosis.

Launch: `bash scripts/start_pbs18_bootstrap_followup.sh`.

Artifacts: `artifacts/pbs18_20261103/bootstrap_depth4/`.
Live log: `artifacts/pbs18_20261103/bootstrap_followup.log`.

## Results

Started at approximately 18:27 UTC, after nine correctness tests and the
deployment diagnosis. Round one generated 3,584 targets in **62.45 seconds**;
the whole round took **286 seconds**, including fitting and exact evaluations.
It retained the 1.3117869% incumbent. Fitting checkpoints at 1,000/2,000 steps
scored 1.37258%/1.86724%, despite lower training loss.

**Completed:** all four rounds retained that same incumbent. They took 286, 271,
271 and 274 seconds respectively: about 18.4 minutes total, generating 14,336
new target rows. No candidate improved the primary exact policy gap. The lower-LR
retention check below also failed to improve it. Final independent evaluation
of the selected model's 32-private-seed sampled-block policy gave **1.42039%**
gap; this is a different deployment from the 1.31179% averaged-block policy.

![Bootstrap fitting and retained policy gaps](../../figures/pbs18_bootstrap_20261103.png)

[Scores, fitting curves and independent checks](../../data/pbs18_bootstrap_20261103.json).

The bounded target-generation pipeline is practical, but this particular
warm-started learning recipe did **not** improve the policy. Falling training
loss does not establish a better search policy. These four rounds do not isolate
whether the limiting factor is target bias, belief coverage, fitting, or policy
construction, and do not establish that bootstrapping cannot work. The incumbent
and rejected candidates are preserved. The PBS job has finished; no 30-claim
run was launched automatically.

### Bounded fitting fallback

If the four-round loop improves by less than 0.1 percentage points, run one
fitting-only check on its existing targets: LR 0.00003, 1,000 steps, evaluations
every 250 steps, and up to 8,192 early belief anchors labelled by the incumbent
network's own predictions. These anchors reuse old *inputs*, not their exact
teacher values. This tests retention of the incumbent's function outside the
fresh training batch. It builds no new early teacher labels. Retain the incumbent
unless the actual policy gap improves by at least 0.0001 percentage points.
The final initial-versus-selected hidden-seed evaluation includes this candidate
if it is promoted. This is an explicitly recorded fitting ablation, not a
retroactive change to the four-round recipe.

## Gate for 30 claims

First establish that this loop runs correctly and whether it improves or retains
policy quality at depth four. Then port the same bounded-target mechanism to
35-hand, 30-claim local searches and on-demand deployment, using approximate
whole-game attackers rather than a dense full-policy table. Keep terminal
teachers limited to cheap late positions. A 30-claim pilot requires its own model
and measurements; the 18-claim weights are not directly transferable.
