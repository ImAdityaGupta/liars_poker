from __future__ import annotations

import torch
import torch.nn.functional as functional

from liars_poker.algo.action_value_baseline import ActionValueReplay, action_value_model


def risk_inclusion_probabilities(
    risk: torch.Tensor, eligible: torch.Tensor, sample_counts: torch.Tensor,
    floor_fraction: float = 0.5,
) -> torch.Tensor:
    counts = eligible.sum(dim=1)
    budgets = torch.minimum(sample_counts, counts).to(torch.float64)
    base = floor_fraction * budgets / counts.clamp_min(1)
    probabilities = base[:, None] * eligible.to(torch.float64)
    weights = torch.sqrt(torch.nan_to_num(risk.double(), nan=0.0, posinf=0.0).clamp_min(0))
    weights = weights * eligible
    for _ in range(eligible.shape[1] + 1):
        remaining = (budgets - probabilities.sum(dim=1)).clamp_min(0)
        if bool((remaining < 1e-9).all()):
            break
        available = eligible & (probabilities < 1 - 1e-12)
        scaled = weights * available
        empty = scaled.sum(dim=1) <= 0
        scaled = torch.where(empty[:, None], available.double(), scaled)
        shares = remaining[:, None] * scaled / scaled.sum(dim=1, keepdim=True).clamp_min(1e-12)
        probabilities += torch.minimum(shares, (1 - probabilities).clamp_min(0)) * available
    return probabilities


def decision_aware_risk(risk: torch.Tensor, action_values: torch.Tensor,
                        eligible: torch.Tensor, call_value: torch.Tensor | None = None) -> torch.Tensor:
    deviation = torch.sqrt(torch.nan_to_num(risk.float(), nan=0.0, posinf=0.0).clamp_min(0))
    best_value = action_values.masked_fill(~eligible, -torch.inf).max(dim=1, keepdim=True).values
    best_value = torch.where(eligible.any(dim=1, keepdim=True), best_value,
                             torch.zeros_like(best_value))
    if call_value is not None:
        best_value = torch.maximum(best_value, call_value[:, None])
    gap = (best_value - action_values).clamp_min(0)
    relative_gap = gap / deviation.clamp_min(0.05)
    relevance = (1 + relative_gap.square()).reciprocal()
    return risk * relevance.square()


def decision_aware_optional_counts(
    counts: torch.Tensor, eligible: torch.Tensor, gap: torch.Tensor,
    risk: torch.Tensor, decision: int,
) -> torch.Tensor:
    if decision == 0:
        return counts
    confident = ((gap > 3 * risk.sqrt() + 0.1) | ~eligible).all(dim=1)
    reduced = 2 if decision == 1 else 1
    return torch.where(confident, counts.clamp_max(reduced), counts)


def policy_inclusion_probabilities(
    policy: torch.Tensor, eligible: torch.Tensor, sample_counts: torch.Tensor,
) -> torch.Tensor:
    weights = torch.nan_to_num(policy.double(), nan=0.0, posinf=0.0).clamp_min(0)
    weights = weights * eligible
    support = (weights > 0).sum(dim=1)
    budgets = torch.minimum(sample_counts.to(torch.float64), support.to(torch.float64))
    probabilities = torch.zeros_like(weights)
    for _ in range(policy.shape[1] + 1):
        remaining = (budgets - probabilities.sum(dim=1)).clamp_min(0)
        if bool((remaining < 1e-10).all()):
            break
        available = eligible & (weights > 0) & (probabilities < 1 - 1e-12)
        scaled = weights * available
        shares = remaining[:, None] * scaled / scaled.sum(dim=1, keepdim=True).clamp_min(1e-300)
        probabilities += torch.minimum(shares, (1 - probabilities).clamp_min(0)) * available
    return probabilities


def fixed_size_sample(
    probabilities: torch.Tensor, generator: torch.Generator | None = None,
) -> torch.Tensor:
    permutation = torch.rand(probabilities.shape, device=probabilities.device,
                             generator=generator).argsort(dim=1)
    permuted = probabilities.gather(1, permutation)
    cumulative = permuted.cumsum(dim=1)
    offset = torch.rand((len(probabilities), 1), dtype=probabilities.dtype,
                        device=probabilities.device, generator=generator)
    selected = torch.floor(cumulative - offset) > torch.floor(cumulative - permuted - offset)
    result = torch.zeros_like(selected)
    result.scatter_(1, permutation, selected)
    return result


class ActionRiskFitter:
    def __init__(self, input_dim: int, action_dim: int, *, device: str = "cuda",
                 hidden_size: int = 256) -> None:
        self.device = torch.device(device)
        self.input_dim = input_dim
        self.action_dim = action_dim
        self.hidden_size = hidden_size
        with torch.random.fork_rng(devices=[]):
            self.model = action_value_model(input_dim, action_dim, hidden_size).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        self.random = torch.Generator().manual_seed(24_131)
        self.ready = False

    def fit(self, replay: ActionValueReplay, q_model: torch.nn.Module, *,
            steps: int = 100, batch_size: int = 1024) -> dict:
        if replay.train_size < batch_size or replay.validation_size < 256:
            return {"ready": self.ready, "train_rows": replay.train_size,
                    "validation_rows": replay.validation_size}
        self.model.train()
        losses = []
        label_mean = 0.0
        for _ in range(steps):
            ids = torch.randint(replay.train_size, (batch_size,), generator=self.random)
            inputs = replay.train_inputs.index_select(0, ids).to(self.device)
            actions = replay.train_actions.index_select(0, ids).to(self.device)
            values = replay.train_values.index_select(0, ids).to(self.device)
            with torch.inference_mode():
                q_values = q_model(inputs).gather(1, actions[:, None]).squeeze(1)
                labels = (values - q_values).square()
            prediction = functional.softplus(self.model(inputs).gather(1, actions[:, None]).squeeze(1))
            loss = (prediction - labels).square().mean()
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Non-finite action-risk loss")
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, error_if_nonfinite=True)
            self.optimizer.step()
            losses.append(float(loss.detach()))
            label_mean += float(labels.mean()) / steps
        self.model.eval()
        squared_error = constant_error = 0.0
        with torch.inference_mode():
            for start in range(0, replay.validation_size, 4096):
                end = min(start + 4096, replay.validation_size)
                inputs = replay.validation_inputs[start:end].to(self.device)
                actions = replay.validation_actions[start:end].to(self.device)
                values = replay.validation_values[start:end].to(self.device)
                q_values = q_model(inputs).gather(1, actions[:, None]).squeeze(1)
                labels = (values - q_values).square()
                prediction = functional.softplus(self.model(inputs).gather(1, actions[:, None]).squeeze(1))
                squared_error += float((prediction - labels).square().sum())
                constant_error += float((labels - label_mean).square().sum())
        model_mse = squared_error / replay.validation_size
        constant_mse = constant_error / replay.validation_size
        self.ready = bool(torch.isfinite(torch.tensor(model_mse)) and
                          model_mse < 0.99 * constant_mse)
        return {"ready": self.ready, "train_rows": replay.train_size,
                "validation_rows": replay.validation_size,
                "train_loss": sum(losses) / len(losses),
                "validation_mse": model_mse, "constant_validation_mse": constant_mse}

    def state_dict(self) -> dict:
        return {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                "random_state": self.random.get_state(), "ready": self.ready,
                "hidden_size": self.hidden_size}

    def load_state_dict(self, state: dict) -> None:
        if state["hidden_size"] != self.hidden_size:
            raise ValueError("Risk-model hidden size differs from checkpoint")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.random.set_state(state["random_state"])
        self.ready = bool(state["ready"])
