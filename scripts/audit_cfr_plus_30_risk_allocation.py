"""Compare residual-risk and decision-aware inclusion on saved traversal states."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.action_risk import (
    ActionRiskFitter, decision_aware_risk, risk_inclusion_probabilities,
)
from liars_poker.algo.action_value_baseline import ActionValueFitter
from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser


def audit(checkpoint: Path, sample_rows: int) -> dict:
    torch.set_num_threads(2)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    trainer = DeepCFRPlusTrainer.load_checkpoint(checkpoint, device="cuda")
    traverser = GPUDeepCFRPlusTraverser(trainer)
    input_dim = state["action_value_replay"]["input_dim"]
    action_dim = trainer.encoder.action_dim
    q_state = state["action_value_fitter"]
    risk_state = state["action_risk_fitter"]
    q_fitter = ActionValueFitter(input_dim, action_dim, hidden_size=q_state["hidden_size"])
    q_fitter.load_state_dict(q_state)
    risk_fitter = ActionRiskFitter(input_dim, action_dim, hidden_size=risk_state["hidden_size"])
    risk_fitter.load_state_dict(risk_state)
    q_fitter.model.eval()
    risk_fitter.model.eval()
    replay = state["action_value_replay"]
    inputs = replay["train_inputs"]
    generator = torch.Generator().manual_seed(20261011)
    indices = torch.randperm(len(inputs), generator=generator)[:sample_rows]
    inputs = torch.unique(inputs.index_select(0, indices), dim=0)
    del state
    totals = {str(depth): {"states": 0, "optional_slots": 0.0,
                           "old_dominated_slots": 0.0, "new_dominated_slots": 0.0,
                           "old_low_q_slots": 0.0, "new_low_q_slots": 0.0,
                           "confidently_dominated_states": 0,
                           "gated_optional_slots": 0.0}
              for depth in range(3)}
    claim_ids = torch.arange(action_dim - 1, device="cuda")
    with torch.inference_mode():
        for chunk in inputs.split(1024):
            rows = chunk.to("cuda")
            history = rows[:, 2 * trainer.spec.ranks:]
            count = history.sum(dim=1).long()
            last_claim = torch.where(history.bool(), claim_ids[None, :], -1).max(dim=1).values
            eligible = claim_ids[None, :] > last_claim[:, None]
            q_values = q_fitter.model(rows)[:, 1:]
            risks = torch.nn.functional.softplus(risk_fitter.model(rows)[:, 1:])
            for actor in (0, 1):
                actor_rows = (count.remainder(2) == actor).nonzero(as_tuple=False).squeeze(1)
                if not actor_rows.numel():
                    continue
                own = rows.index_select(0, actor_rows)[:, actor * trainer.spec.ranks:
                                                          (actor + 1) * trainer.spec.ranks]
                features = trainer.encoder.extend_torch(torch.cat((own, history.index_select(0, actor_rows)), dim=1))
                regret = trainer.regret_values_tensor(actor, features).float()[:, 1:]
                legal = eligible.index_select(0, actor_rows)
                priority = regret.masked_fill(~legal, -torch.inf).argsort(dim=1, descending=True)[:, :2]
                optional = legal.clone()
                optional.scatter_(1, priority, False)
                depth = count.index_select(0, actor_rows).div(2, rounding_mode="floor").clamp_max(2)
                q = q_values.index_select(0, actor_rows)
                risk = risks.index_select(0, actor_rows)
                actor_inputs = rows.index_select(0, actor_rows)
                total_counts = (actor_inputs[:, :trainer.spec.ranks]
                                + actor_inputs[:, trainer.spec.ranks:2 * trainer.spec.ranks])
                call_q = traverser._terminal_values(
                    last_claim.index_select(0, actor_rows),
                    torch.arange(len(actor_rows), device="cuda"),
                    caller=actor, traverser=actor, total_counts=total_counts,
                )
                call_q = torch.where(last_claim.index_select(0, actor_rows) >= 0,
                                     call_q, torch.full_like(call_q, -torch.inf))
                best = torch.maximum(q.masked_fill(~legal, -torch.inf).max(dim=1).values,
                                     call_q)[:, None]
                gap = best - q
                dominated = (gap > 2 * risk.sqrt()) & (gap > 0.1) & optional
                confidently_dominated = ((gap > 3 * risk.sqrt() + 0.1) | ~optional).all(dim=1)
                low_q = (q < 0) & optional
                for depth_index in range(3):
                    keep = (depth == depth_index) & (optional.sum(dim=1) > [30, 12, 6][depth_index] - 2)
                    if not keep.any():
                        continue
                    slots = torch.full((int(keep.sum()),), [30, 12, 6][depth_index] - 2,
                                       device="cuda", dtype=torch.long)
                    old = risk_inclusion_probabilities(risk[keep], optional[keep], slots)
                    new = risk_inclusion_probabilities(
                        decision_aware_risk(risk[keep], q[keep], legal[keep], call_q[keep]), optional[keep], slots,
                    )
                    result = totals[str(depth_index)]
                    result["states"] += len(slots)
                    result["optional_slots"] += float(slots.sum())
                    result["old_dominated_slots"] += float((old * dominated[keep]).sum())
                    result["new_dominated_slots"] += float((new * dominated[keep]).sum())
                    result["old_low_q_slots"] += float((old * low_q[keep]).sum())
                    result["new_low_q_slots"] += float((new * low_q[keep]).sum())
                    result["confidently_dominated_states"] += int(confidently_dominated[keep].sum())
                    reduced = 2 if depth_index == 1 else 1
                    result["gated_optional_slots"] += float(torch.where(
                        confidently_dominated[keep], torch.full_like(slots, reduced), slots,
                    ).sum())
    return {"checkpoint": str(checkpoint), "sampled_unique_states": len(inputs),
            "risk_ready_at_checkpoint": risk_state["ready"], "by_decision_depth": totals}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--sample-rows", type=int, default=8192)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.checkpoint, args.sample_rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
