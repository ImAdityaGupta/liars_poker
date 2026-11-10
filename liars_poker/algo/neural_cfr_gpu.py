from __future__ import annotations

from typing import Dict, List

import torch

from liars_poker.algo.packed_history import PackedHistory
from liars_poker.algo.terminal_payoffs import ExactTerminalPayoffs
from liars_poker.core import card_rank, generate_deck
from liars_poker.infoset import CALL


class GPUDeepCFRTraverser:
    """Tensorized external-sampling traversal with device-resident records."""

    KIND_RANK_HIGH = 0
    KIND_PAIR = 1
    KIND_TWO_PAIR = 2
    KIND_TRIPS = 3
    KIND_FULL_HOUSE = 4
    KIND_QUADS = 5

    def __init__(self, trainer) -> None:
        self.trainer = trainer
        self.spec = trainer.spec
        self.rules = trainer.rules
        self.encoder = trainer.encoder
        self.device = trainer.device
        self.k = self.encoder.k
        self.action_dim = self.encoder.action_dim
        self.ranks = self.spec.ranks
        self.history = PackedHistory(self.k, self.device)
        self.exact_payoffs = ExactTerminalPayoffs(self.rules, self.device) if self.spec.allow_exact else None

        deck_ranks = [card_rank(card, self.spec) - 1 for card in generate_deck(self.spec)]
        self.deck_ranks = torch.tensor(deck_ranks, dtype=torch.long, device=self.device)
        legal_masks = torch.zeros(
            (self.k + 1, self.action_dim),
            dtype=torch.bool,
            device=self.device,
        )
        for last_claim in range(-1, self.k):
            ref = None if last_claim < 0 else last_claim
            legal = self.rules.legal_actions_from_last(ref)
            cols = [self.rules.action_column(action) for action in legal]
            legal_masks[last_claim + 1, cols] = True
        self.legal_masks = legal_masks

        kind_codes: List[int] = []
        rank_a: List[int] = []
        rank_b: List[int] = []
        for kind, value in self.rules.claims:
            if kind == "RankHigh":
                kind_codes.append(self.KIND_RANK_HIGH)
                rank_a.append(value - 1)
                rank_b.append(-1)
            elif kind == "Pair":
                kind_codes.append(self.KIND_PAIR)
                rank_a.append(value - 1)
                rank_b.append(-1)
            elif kind == "TwoPair":
                low, high = self.rules.two_pair_ranks[value]
                kind_codes.append(self.KIND_TWO_PAIR)
                rank_a.append(low - 1)
                rank_b.append(high - 1)
            elif kind == "Trips":
                kind_codes.append(self.KIND_TRIPS)
                rank_a.append(value - 1)
                rank_b.append(-1)
            elif kind == "FullHouse":
                trip, pair = self.rules.full_house_ranks[value]
                kind_codes.append(self.KIND_FULL_HOUSE)
                rank_a.append(trip - 1)
                rank_b.append(pair - 1)
            elif kind == "Quads":
                kind_codes.append(self.KIND_QUADS)
                rank_a.append(value - 1)
                rank_b.append(-1)
            else:
                raise ValueError(f"Unsupported claim kind: {kind}")

        self.claim_kind = torch.tensor(kind_codes, dtype=torch.long, device=self.device)
        self.claim_rank_a = torch.tensor(rank_a, dtype=torch.long, device=self.device)
        self.claim_rank_b = torch.tensor(rank_b, dtype=torch.long, device=self.device)

    def _sample_deals(
        self,
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        deck_size = int(self.deck_ranks.numel())
        draw_count = self.spec.total_cards
        order = torch.rand(
            (batch_size, deck_size),
            device=self.device,
        ).topk(draw_count, dim=1).indices
        ranks = self.deck_ranks.index_select(0, order.reshape(-1)).reshape(
            batch_size,
            draw_count,
        )
        p1_ranks = ranks[:, : self.spec.hand_size_for(0)]
        p2_ranks = ranks[:, self.spec.hand_size_for(0) :]

        p1_counts = torch.zeros(
            (batch_size, self.ranks),
            dtype=torch.float32,
            device=self.device,
        )
        p2_counts = torch.zeros_like(p1_counts)
        ones = torch.ones_like(p1_ranks, dtype=torch.float32)
        p1_counts.scatter_add_(1, p1_ranks, ones)
        p2_counts.scatter_add_(1, p2_ranks, torch.ones_like(p2_ranks, dtype=torch.float32))
        return p1_counts, p2_counts, p1_counts + p2_counts

    def _features(
        self,
        actor: int,
        deal_idx: torch.Tensor,
        histories: torch.Tensor,
        p1_counts: torch.Tensor,
        p2_counts: torch.Tensor,
    ) -> torch.Tensor:
        hand_counts = (p1_counts if actor == 0 else p2_counts).index_select(
            0,
            deal_idx,
        )
        history = self.history.features(histories)
        return torch.cat((hand_counts, history), dim=1)

    def _strategy_batch(
        self,
        actor: int,
        features: torch.Tensor,
        legal_mask: torch.Tensor,
    ) -> torch.Tensor:
        model = self.trainer.advantage_nets[actor]
        with torch.inference_mode():
            with self.trainer._autocast():
                values = self.trainer._forward(model, features)
            values = values.float()
            mask_float = legal_mask.float()
            positive = torch.relu(values) * mask_float
            totals = positive.sum(dim=1, keepdim=True)
            matched = positive / totals.clamp_min(1e-8)
            if self.trainer.highest_regret_fallback:
                masked_values = values.masked_fill(~legal_mask, -torch.inf)
                fallback = torch.zeros_like(values).scatter_(
                    1,
                    masked_values.argmax(dim=1, keepdim=True),
                    1.0,
                )
            else:
                fallback = mask_float / mask_float.sum(dim=1, keepdim=True).clamp_min(1.0)
            return torch.where(totals > 0.0, matched, fallback)

    def _terminal_values(
        self,
        last_claim: torch.Tensor,
        deal_idx: torch.Tensor,
        *,
        caller: int,
        traverser: int,
        total_counts: torch.Tensor,
    ) -> torch.Tensor:
        safe_claim = last_claim.clamp_min(0)
        counts = total_counts.index_select(0, deal_idx)
        row = torch.arange(len(last_claim), dtype=torch.long, device=self.device)

        kind = self.claim_kind.index_select(0, safe_claim)
        rank_a = self.claim_rank_a.index_select(0, safe_claim)
        rank_b = self.claim_rank_b.index_select(0, safe_claim)
        count_a = counts[row, rank_a]
        count_b = counts[row, rank_b.clamp_min(0)]

        satisfied = (
            ((kind == self.KIND_RANK_HIGH) & (count_a >= 1))
            | ((kind == self.KIND_PAIR) & (count_a >= 2))
            | ((kind == self.KIND_TWO_PAIR) & (count_a >= 2) & (count_b >= 2))
            | ((kind == self.KIND_TRIPS) & (count_a >= 3))
            | ((kind == self.KIND_FULL_HOUSE) & (count_a >= 3) & (count_b >= 2))
            | ((kind == self.KIND_QUADS) & (count_a >= 4))
        )
        winner = torch.where(
            satisfied,
            torch.full_like(last_claim, 1 - caller),
            torch.full_like(last_claim, caller),
        )
        return torch.where(
            winner == traverser,
            torch.ones_like(count_a),
            -torch.ones_like(count_a),
        )

    def run_traversals(self, traverser: int, batch_size: int) -> Dict[str, int]:
        p1_counts, p2_counts, total_counts = self._sample_deals(batch_size)
        highest = self.exact_payoffs.highest(total_counts) if self.exact_payoffs is not None else None
        current_deal = torch.arange(batch_size, dtype=torch.long, device=self.device)
        current_history = self.history.zeros(batch_size)
        current_last = torch.full(
            (batch_size,),
            -1,
            dtype=torch.long,
            device=self.device,
        )

        layers: List[Dict[str, torch.Tensor | int | str]] = []
        strategy_features: List[torch.Tensor] = []
        strategy_targets: List[torch.Tensor] = []
        strategy_masks: List[torch.Tensor] = []

        for depth in range(self.k + 1):
            if self.history.rows(current_history) == 0:
                break

            actor = depth & 1
            features = self._features(
                actor,
                current_deal,
                current_history,
                p1_counts,
                p2_counts,
            )
            legal_mask = self.legal_masks.index_select(0, current_last + 1)
            strategy = self._strategy_batch(actor, features, legal_mask)
            terminal_values = self._terminal_values(
                current_last,
                current_deal,
                caller=actor,
                traverser=traverser,
                total_counts=total_counts,
            )

            exact_values = (
                self.exact_payoffs.values(highest, current_last, current_deal,
                                          actor=actor, traverser=traverser)
                if highest is not None else None
            )

            if actor == traverser:
                claim_edges = legal_mask[:, 1:self.k + 1].nonzero(as_tuple=False)
                parent_rows = claim_edges[:, 0]
                claim_ids = claim_edges[:, 1]
                layers.append(
                    {
                        "kind": "traverser",
                        "actor": actor,
                        "features": features,
                        "legal_mask": legal_mask,
                        "strategy": strategy,
                        "call_values": terminal_values,
                        "exact_values": exact_values,
                        "child_parent_rows": parent_rows,
                        "child_cols": claim_ids + 1,
                    }
                )

                current_deal = current_deal.index_select(0, parent_rows)
                current_history = self.history.append(
                    self.history.select(current_history, parent_rows),
                    claim_ids,
                )
                current_last = claim_ids
                continue

            strategy_features.append(features)
            strategy_targets.append(strategy)
            strategy_masks.append(legal_mask)

            sampled_cols = torch.multinomial(strategy, 1).squeeze(1)
            continues = (sampled_cols > 0) & (sampled_cols <= self.k)
            if exact_values is not None:
                terminal_values = torch.where(sampled_cols == self.k + 1, exact_values, terminal_values)
            parent_rows = continues.nonzero(as_tuple=False).squeeze(1)
            child_positions = torch.full(
                (len(sampled_cols),),
                -1,
                dtype=torch.long,
                device=self.device,
            )
            child_positions[continues] = torch.arange(
                parent_rows.numel(),
                dtype=torch.long,
                device=self.device,
            )
            layers.append(
                {
                    "kind": "opponent",
                    "actor": actor,
                    "terminal_values": terminal_values,
                    "continues": continues,
                    "child_positions": child_positions,
                }
            )

            claim_ids = sampled_cols.index_select(0, parent_rows) - 1
            current_deal = current_deal.index_select(0, parent_rows)
            current_history = self.history.append(
                self.history.select(current_history, parent_rows),
                claim_ids,
            )
            current_last = claim_ids

        next_values: torch.Tensor | None = None
        advantage_features: List[torch.Tensor] = []
        advantage_targets: List[torch.Tensor] = []
        advantage_masks: List[torch.Tensor] = []

        for layer in reversed(layers):
            if layer["kind"] == "opponent":
                terminal_values = layer["terminal_values"]
                continues = layer["continues"]
                child_positions = layer["child_positions"]
                values = terminal_values.clone()
                if next_values is not None and next_values.numel():
                    values[continues] = next_values.index_select(
                        0,
                        child_positions[continues],
                    )
                next_values = values
                continue

            strategy = layer["strategy"]
            legal_mask = layer["legal_mask"]
            action_values = torch.zeros_like(strategy)
            call_legal = legal_mask[:, 0]
            action_values[call_legal, 0] = layer["call_values"][call_legal]
            if layer["exact_values"] is not None:
                action_values[:, self.k + 1] = layer["exact_values"] * legal_mask[:, self.k + 1]
            child_parent_rows = layer["child_parent_rows"]
            if next_values is not None and next_values.numel():
                action_values[
                    child_parent_rows,
                    layer["child_cols"],
                ] = next_values

            node_values = (strategy * action_values).sum(dim=1)
            targets = (action_values - node_values[:, None]) * legal_mask
            advantage_features.append(layer["features"])
            advantage_targets.append(targets)
            advantage_masks.append(legal_mask)
            next_values = node_values

        advantage_count = 0
        if advantage_features:
            features = torch.cat(advantage_features, dim=0)
            targets = torch.cat(advantage_targets, dim=0)
            masks = torch.cat(advantage_masks, dim=0)
            advantage_count = int(features.shape[0])
            self.trainer._add_device_records(
                self.trainer.advantage_buffers[traverser],
                self.trainer.advantage_validation_buffers[traverser],
                features,
                targets,
                masks,
                float(self.trainer.iteration),
            )

        strategy_count = 0
        if strategy_features:
            features = torch.cat(strategy_features, dim=0)
            targets = torch.cat(strategy_targets, dim=0)
            masks = torch.cat(strategy_masks, dim=0)
            strategy_count = int(features.shape[0])
            actor_pid = 1 - traverser
            weight = (
                1.0
                if self.trainer.strategy_weighting == "uniform"
                else float(self.trainer.iteration)
            )
            self.trainer._add_device_records(
                self.trainer.strategy_buffers[actor_pid],
                self.trainer.strategy_validation_buffers[actor_pid],
                features,
                targets,
                masks,
                weight,
            )

        return {
            "advantage_records": advantage_count,
            "strategy_records": strategy_count,
        }
