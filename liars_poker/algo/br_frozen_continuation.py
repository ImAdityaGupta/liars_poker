from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from liars_poker.core import GameSpec
from liars_poker.policies.neural import InfosetEncoder
from liars_poker.algo.br_fitted_return import DeviceReturnReplay
from liars_poker.algo.br_fitted_return_action_conditioned import ActionConditionedFittedReturnBRTrainer
from liars_poker.algo.br_limited_continuation import ContinuationValueBatchedBestResponse


class FrozenContinuationValue:
    def __init__(self, spec: GameSpec, device="cpu", hidden_sizes=(512, 512)):
        self.spec = spec
        self.device = torch.device(device)
        self.encoder = InfosetEncoder(spec)
        self.hidden_sizes = tuple(hidden_sizes)
        self.models = []
        for _ in range(2):
            layers = []
            input_size = self.encoder.input_dim
            for width in hidden_sizes:
                layers.extend((nn.Linear(input_size, width), nn.ReLU()))
                input_size = width
            layers.extend((nn.Linear(input_size, 1), nn.Tanh()))
            model = nn.Sequential(*layers).to(self.device)
            nn.init.zeros_(model[-2].weight)
            nn.init.zeros_(model[-2].bias)
            self.models.append(model)

    @torch.inference_mode()
    def predict_values(self, features: np.ndarray, seat: int) -> np.ndarray:
        self.models[seat].eval()
        result = self.models[seat](torch.as_tensor(features, device=self.device)).flatten()
        if not torch.isfinite(result).all():
            raise FloatingPointError("Non-finite continuation predictions")
        return result.cpu().numpy()

    def save(self, path: Path) -> None:
        torch.save({"spec": self.spec.to_json(), "hidden_sizes": self.hidden_sizes,
                    "models": [model.state_dict() for model in self.models]}, path)


class FrozenContinuationTrainer(ActionConditionedFittedReturnBRTrainer):
    def __init__(self, opponent, responder, *, device="cpu", seed=17,
                 capacity=500_000, hidden_sizes=(512, 512)):
        if opponent.spec != responder.spec:
            raise ValueError("Opponent and frozen responder specs differ")
        super().__init__(
            opponent.spec, opponent, device=device, seed=seed, replay_capacity=1,
            state_hidden_sizes=responder.state_hidden_sizes,
            action_hidden_sizes=responder.action_hidden_sizes,
            embedding_dim=responder.embedding_dim,
        )
        for model, saved in zip(self.q_nets, (responder.model_p1, responder.model_p2)):
            model.load_state_dict(saved.state_dict())
            model.requires_grad_(False)
            model.eval()
            model.cache_actions(self.action_features)
        self.value = FrozenContinuationValue(self.spec, self.device, hidden_sizes)
        self.value_buffers = [DeviceReturnReplay(capacity, self.encoder.input_dim, self.device)
                              for _ in range(2)]
        self.value_optimizers = [torch.optim.Adam(model.parameters(), lr=1e-3)
                                 for model in self.value.models]

    @torch.inference_mode()
    def collect_values(self, seat: int, episodes: int, prefix_epsilon=0.4,
                       cut_probability=0.35) -> tuple[torch.Tensor, torch.Tensor]:
        first, second, total = self._sample_deals(episodes)
        deals = torch.arange(episodes, device=self.device)
        histories = self.history.zeros(episodes)
        last = torch.full((episodes,), -1, device=self.device, dtype=torch.long)
        if seat == 1:
            opening = self._opponent_actions(0, deals, histories, last, first, second)
            last = opening - 1
            histories = self.history.from_claims(last)
        features_out, returns_out = [], []
        while deals.numel():
            features = self._features(seat, deals, histories, first, second)
            legal = self.legal_masks.index_select(0, last + 1)
            cut = torch.rand(len(deals), device=self.device, generator=self.generator) < cut_probability
            if cut.any():
                rows = cut.nonzero(as_tuple=False).flatten()
                selected_features = features.index_select(0, rows)
                actions = self._select_actions(seat, selected_features,
                                               legal.index_select(0, rows), 0.0)
                returns = self._complete_returns(
                    seat, deals.index_select(0, rows), self.history.select(histories, rows),
                    last.index_select(0, rows), actions, first, second, total,
                )
                features_out.append(selected_features)
                returns_out.append(returns)
            rows = (~cut).nonzero(as_tuple=False).flatten()
            if not rows.numel():
                break
            deals = deals.index_select(0, rows)
            histories = self.history.select(histories, rows)
            last = last.index_select(0, rows)
            actions = self._select_actions(seat, features.index_select(0, rows),
                                           legal.index_select(0, rows), prefix_epsilon)
            _, done, histories, last, _, _ = self._advance_actions(
                seat, deals, histories, last, actions, first, second, total,
            )
            rows = (~done).nonzero(as_tuple=False).flatten()
            deals = deals.index_select(0, rows)
            histories = self.history.select(histories, rows)
            last = last.index_select(0, rows)
        if not features_out:
            return (torch.empty((0, self.encoder.input_dim), device=self.device),
                    torch.empty(0, device=self.device))
        return torch.cat(features_out), torch.cat(returns_out)

    def add_values(self, seat: int, features: torch.Tensor, returns: torch.Tensor) -> None:
        self.value_buffers[seat].add_many(
            features, torch.zeros(len(features), dtype=torch.long, device=self.device), returns,
        )

    def fit_values(self, seat: int, steps=50, batch_size=4096, learning_rate=1e-3) -> float:
        model, optimizer = self.value.models[seat], self.value_optimizers[seat]
        model.train()
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        losses = []
        for _ in range(steps):
            features, _, targets = self.value_buffers[seat].sample(batch_size, self.generator)
            loss = (model(features).flatten() - targets).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite frozen-continuation loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gradient):
                raise FloatingPointError("Non-finite frozen-continuation gradient")
            optimizer.step()
            losses.append(loss.item())
        model.eval()
        return float(np.mean(losses))


class FrozenValueBatchedBestResponse(ContinuationValueBatchedBestResponse):
    def _cache_leaf_values(self, histories: list[int], hand: int, seat: int) -> None:
        missing = [(history, hand, seat) for history in dict.fromkeys(histories)
                   if (history, hand, seat) not in self._leaf_values]
        if not missing:
            return
        features = np.stack([
            self.continuation.encoder.encode(
                self.hands[hand], tuple(claim for claim in range(self.k) if history >> claim & 1),
            ) for history, _, _ in missing
        ])
        predictions = self.continuation.predict_values(features, seat)
        for key, prediction in zip(missing, predictions):
            history = key[0]
            reach = self._reach(history, seat)
            mass = float((self.blockers[hand] * reach).sum())
            call = self._win(history, hand, seat, seat, reach) / mass if mass > 0 else 0.0
            self._leaf_values[key] = max(call, float(np.clip((prediction + 1) / 2, 0, 1)))
        while len(self._leaf_values) > 100_000:
            self._leaf_values.popitem(last=False)
