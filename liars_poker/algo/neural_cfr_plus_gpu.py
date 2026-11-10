from __future__ import annotations

from collections import OrderedDict
import math
import time
from typing import Dict, List

import torch

from liars_poker.algo.action_risk import (
    decision_aware_optional_counts,
    decision_aware_risk,
    fixed_size_sample,
    policy_inclusion_probabilities,
    risk_inclusion_probabilities,
)
from liars_poker.algo.packed_history import PackedHistory
from liars_poker.algo.terminal_payoffs import ExactTerminalPayoffs
from liars_poker.core import card_rank, generate_deck, possible_starting_hands
from liars_poker.infoset import CALL


def action_value_record_budget(limit: int, roots: int, reference_batch: int = 0) -> int:
    if reference_batch <= 0:
        return limit
    return limit * max(1, (roots + reference_batch - 1) // reference_batch)


def action_value_limit_for_batch(base_limit: int, base_batch: int, roots: int,
                                 batch: int, reference_batch: int) -> int:
    if min(base_limit, base_batch, roots, batch, reference_batch) <= 0:
        raise ValueError("Q record budget inputs must be positive")
    effective_base = min(base_batch, roots)
    baseline_budget = action_value_record_budget(base_limit, effective_base, reference_batch)
    groups = max(1, math.ceil(batch / reference_batch))
    return max(1, math.ceil(baseline_budget * batch / effective_base / groups))


class _DeviceRecordAccumulator:
    def __init__(
        self,
        trainer,
        buffer,
        validation_buffer,
        *,
        flush_size: int,
        commit_records: bool,
    ) -> None:
        self.trainer = trainer
        self.buffer = buffer
        self.validation_buffer = validation_buffer
        self.flush_size = int(flush_size)
        self.commit_records = bool(commit_records)
        self.features: List[torch.Tensor] = []
        self.targets: List[torch.Tensor] = []
        self.masks: List[torch.Tensor] = []
        self.weights: List[torch.Tensor] = []
        self.pending = 0
        self.count = 0

    def append(
        self,
        features: torch.Tensor,
        targets: torch.Tensor,
        masks: torch.Tensor,
        weights: torch.Tensor,
    ) -> None:
        rows = int(features.shape[0])
        if rows == 0:
            return
        self.count += rows
        if not self.commit_records:
            return
        self.features.append(features)
        self.targets.append(targets)
        self.masks.append(masks)
        self.weights.append(weights)
        self.pending += rows
        if self.pending >= self.flush_size:
            self.flush()

    def flush(self) -> None:
        if not self.commit_records or not self.features:
            self.features.clear()
            self.targets.clear()
            self.masks.clear()
            self.weights.clear()
            self.pending = 0
            return
        self.trainer._add_device_records(
            self.buffer,
            self.validation_buffer,
            torch.cat(self.features, dim=0),
            torch.cat(self.targets, dim=0),
            torch.cat(self.masks, dim=0),
            torch.cat(self.weights, dim=0),
        )
        self.features.clear()
        self.targets.clear()
        self.masks.clear()
        self.weights.clear()
        self.pending = 0


class GPUDeepCFRPlusTraverser:
    """Tensorized external-sampling traversal for neural CFR+."""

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
        self.exact_payoffs = ExactTerminalPayoffs(self.rules, self.device) if self.spec.allow_exact else None
        self.action_sample_count = trainer.traverser_action_sample_count
        self.action_sample_fraction = trainer.traverser_action_sample_fraction
        self.action_min_sample_count = trainer.traverser_action_min_sample_count
        self.action_full_first = trainer.traverser_action_full_first
        self.action_sample_schedule = trainer.traverser_action_sample_schedule
        self.action_priority_count = trainer.traverser_action_priority_count
        self.q_priority_count = getattr(trainer, "traverser_action_q_priority_count", 0)
        self.action_baseline = trainer.traverser_action_baseline
        self.opponent_action_value_baseline = trainer.opponent_action_value_baseline
        self.action_sample_mode = trainer.traverser_action_sample_mode
        self.opponent_action_mode = trainer.opponent_action_mode
        self.action_value_model = None
        self.action_risk_model = getattr(trainer, "action_risk_model", None)
        self.action_risk_selection_mode = getattr(trainer, "action_risk_selection_mode", "residual")
        self.action_risk_generator = getattr(trainer, "action_risk_generator", None)
        if self.action_baseline == "learned" or (
            self.opponent_action_value_baseline and trainer.action_value_model_path is not None
        ):
            payload = torch.load(
                trainer.action_value_model_path, map_location="cpu", weights_only=True
            )
            if (payload["input_dim"] != 2 * self.ranks + self.k
                    or payload["action_dim"] != self.action_dim):
                raise ValueError("Action-value baseline dimensions do not match the game.")
            hidden_size = payload.get("hidden_size", 256)
            with torch.random.fork_rng(devices=[]):
                self.action_value_model = torch.nn.Sequential(
                    torch.nn.Linear(payload["input_dim"], hidden_size), torch.nn.ReLU(),
                    torch.nn.Linear(hidden_size, hidden_size), torch.nn.ReLU(),
                    torch.nn.Linear(hidden_size, payload["action_dim"]),
                ).to(self.device)
            self.action_value_model.load_state_dict(payload["state_dict"])
            self.action_value_model.eval()
        self.call_averaging = getattr(trainer, "call_averaging", False)
        self.call_averaging_max_depth = getattr(trainer, "call_averaging_max_depth", None)
        self.call_averaging_opportunities = getattr(trainer, "call_averaging_opportunities", None)
        self.call_averaging_row_cap = getattr(trainer, "call_averaging_row_cap", 65_536)
        self.call_averaging_cache_size = getattr(trainer, "call_averaging_cache_size", 0)
        self.call_averaging_cache = OrderedDict()
        self.history = PackedHistory(self.k, self.device)
        if self.call_averaging:
            if trainer.traversal_streaming:
                raise ValueError("Call averaging currently requires nonstreamed GPU traversal")
            if not self.spec.suit_symmetry:
                raise ValueError("Call averaging currently requires rank-multiset hands")
            from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor
            hands_by_player = [possible_starting_hands(self.spec, 0)]
            hands_by_player.append(possible_starting_hands(self.spec, 1)
                                   if self.spec.asymmetric_hands else hands_by_player[0])
            self.hand_counts_by_player = []
            self.hand_powers_by_player = []
            self.hand_lookup_by_player = []
            self.opponent_prior_by_player = []
            for pid, hands in enumerate(hands_by_player):
                if pid == 1 and not self.spec.asymmetric_hands:
                    self.hand_counts_by_player.append(self.hand_counts_by_player[0])
                    self.hand_powers_by_player.append(self.hand_powers_by_player[0])
                    self.hand_lookup_by_player.append(self.hand_lookup_by_player[0])
                    self.opponent_prior_by_player.append(self.opponent_prior_by_player[0])
                    continue
                counts = [[sum(card_rank(card, self.spec) == rank for card in hand)
                           for rank in range(1, self.spec.ranks + 1)] for hand in hands]
                counts = torch.tensor(counts, dtype=torch.float32, device=self.device)
                base = self.spec.hand_size_for(pid) + 1
                powers = base ** torch.arange(self.spec.ranks, device=self.device)
                lookup = torch.full((base ** self.spec.ranks,), -1, dtype=torch.long, device=self.device)
                keys = (counts.long() * powers).sum(dim=1)
                lookup[keys] = torch.arange(len(hands), device=self.device)
                self.hand_counts_by_player.append(counts)
                self.hand_powers_by_player.append(powers)
                self.hand_lookup_by_player.append(lookup)
                blockers = torch.tensor([
                    [adjustment_factor(self.spec, own, opp) for opp in hands_by_player[1 - pid]]
                    for own in hands
                ], dtype=torch.float32, device=self.device)
                self.opponent_prior_by_player.append(blockers / blockers.sum(dim=1, keepdim=True))
            both = self.hand_counts_by_player[0][:, None, :] + self.hand_counts_by_player[1][None, :, :]
            truth = []
            for kind, rank in self.rules.claims:
                if kind == "TwoPair":
                    a, b = self.rules.two_pair_ranks[rank]
                    holds = (both[:, :, a - 1] >= 2) & (both[:, :, b - 1] >= 2)
                elif kind == "FullHouse":
                    a, b = self.rules.full_house_ranks[rank]
                    holds = (both[:, :, a - 1] >= 3) & (both[:, :, b - 1] >= 2)
                else:
                    threshold = {"RankHigh": 1, "Pair": 2, "Trips": 3, "Quads": 4}[kind]
                    holds = both[:, :, rank - 1] >= threshold
                truth.append(holds)
            truth = torch.stack(truth)
            self.truth_by_player = (truth, truth.transpose(1, 2))
            if self.spec.allow_exact:
                claim_ids = torch.arange(self.k, device=self.device)[:, None, None]
                highest_by_hand = torch.where(truth, claim_ids, -1).amax(dim=0)
                exact = highest_by_hand[None, :, :] == claim_ids
                self.exact_by_player = (exact, exact.transpose(1, 2))
            if not self.spec.asymmetric_hands:
                self.opponent_hand_counts = self.hand_counts_by_player[0]
                self.hand_powers = self.hand_powers_by_player[0]
                self.hand_lookup = self.hand_lookup_by_player[0]
                self.opponent_prior = self.opponent_prior_by_player[0]
                self.truth_by_hand = truth
                if self.spec.allow_exact:
                    self.exact_by_hand = exact

        deck_ranks = [
            card_rank(card, self.spec) - 1 for card in generate_deck(self.spec)
        ]
        self.deck_ranks = torch.tensor(
            deck_ranks,
            dtype=torch.long,
            device=self.device,
        )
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

        self.claim_kind = torch.tensor(
            kind_codes,
            dtype=torch.long,
            device=self.device,
        )
        self.claim_rank_a = torch.tensor(
            rank_a,
            dtype=torch.long,
            device=self.device,
        )
        self.claim_rank_b = torch.tensor(
            rank_b,
            dtype=torch.long,
            device=self.device,
        )

    def _scheduled_action_sample_count(self, traverser_decision: int) -> int | None:
        if self.action_sample_schedule is None:
            return self.action_sample_count
        idx = min(traverser_decision, len(self.action_sample_schedule) - 1)
        return int(self.action_sample_schedule[idx])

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
        return self.encoder.extend_torch(torch.cat((hand_counts, history), dim=1))

    def _learned_action_values(
        self,
        deal_idx: torch.Tensor,
        histories: torch.Tensor,
        p1_counts: torch.Tensor,
        p2_counts: torch.Tensor,
    ) -> torch.Tensor:
        inputs = torch.cat((
            p1_counts.index_select(0, deal_idx),
            p2_counts.index_select(0, deal_idx),
            self.history.features(histories),
        ), dim=1)
        with torch.inference_mode():
            return self.action_value_model(inputs).float()

    @staticmethod
    def _opponent_sample_backup(
        child_values: torch.Tensor,
        expected_baseline: torch.Tensor,
        sampled_baseline: torch.Tensor,
    ) -> torch.Tensor:
        return expected_baseline + child_values - sampled_baseline

    @staticmethod
    def _opponent_split_backup(
        terminal_values: torch.Tensor,
        call_parents: torch.Tensor,
        call_weights: torch.Tensor,
        call_baselines: torch.Tensor | None,
        child_values: torch.Tensor | None,
        child_parents: torch.Tensor,
        child_weights: torch.Tensor,
        child_baselines: torch.Tensor | None,
        expected_baseline: torch.Tensor | None,
        branch_terminal_values: torch.Tensor | None = None,
    ) -> torch.Tensor:
        values = (torch.zeros_like(terminal_values) if expected_baseline is None
                  else expected_baseline.clone())
        call_values = (terminal_values.index_select(0, call_parents)
                       if branch_terminal_values is None else branch_terminal_values)
        if expected_baseline is not None:
            call_values = call_values - call_baselines
        values.index_add_(0, call_parents, call_weights * call_values)
        if child_values is not None and child_values.numel():
            residuals = child_values
            if expected_baseline is not None:
                residuals = residuals - child_baselines
            values.index_add_(0, child_parents, child_weights * residuals)
        return values

    def _hand_ids(self, counts: torch.Tensor, pid: int = 0) -> torch.Tensor:
        keys = (counts.long() * self.hand_powers_by_player[pid]).sum(dim=1)
        ids = self.hand_lookup_by_player[pid].index_select(0, keys)
        if (ids < 0).any():
            raise ValueError("Encountered an unknown hand type")
        return ids

    def _averaged_call_values(self, traverser: int, caller: int,
                              last_claim: torch.Tensor, deal_idx: torch.Tensor,
                              own_counts: torch.Tensor, posterior: torch.Tensor) -> torch.Tensor:
        own = self._hand_ids(own_counts.index_select(0, deal_idx), traverser)
        truth = self.truth_by_player[traverser][last_claim.clamp_min(0), own].float()
        chance_true = (posterior * truth).sum(dim=1)
        return (1 - 2 * chance_true) if caller == traverser else (2 * chance_true - 1)

    def _averaged_exact_values(self, traverser: int, caller: int,
                               last_claim: torch.Tensor, deal_idx: torch.Tensor,
                               own_counts: torch.Tensor, posterior: torch.Tensor) -> torch.Tensor:
        own = self._hand_ids(own_counts.index_select(0, deal_idx), traverser)
        truth = self.exact_by_player[traverser][last_claim.clamp_min(0), own].float()
        chance_exact = (posterior * truth).sum(dim=1)
        return (2 * chance_exact - 1) if caller == traverser else (1 - 2 * chance_exact)

    def _opponent_action_likelihoods(self, actor: int, histories: torch.Tensor,
                                     last_claim: torch.Tensor,
                                     sampled_cols: torch.Tensor) -> torch.Tensor:
        if not self.call_averaging_cache_size or not sampled_cols.numel():
            probabilities = self._all_hand_probabilities(actor, histories, last_claim)
            return probabilities.gather(
                2, sampled_cols[:, None, None].expand(-1, probabilities.shape[1], 1)
            ).squeeze(2)
        shallow = self.history.features(histories).sum(dim=1) <= 2
        shallow_rows = shallow.nonzero(as_tuple=False).squeeze(1)
        deep_rows = (~shallow).nonzero(as_tuple=False).squeeze(1)
        output = torch.empty(
            (len(sampled_cols), self.hand_counts_by_player[actor].shape[0]),
            device=self.device, dtype=torch.float32,
        )
        if deep_rows.numel():
            probabilities = self._all_hand_probabilities(
                actor, self.history.select(histories, deep_rows),
                last_claim.index_select(0, deep_rows),
            )
            actions = sampled_cols.index_select(0, deep_rows)
            output.index_copy_(0, deep_rows, probabilities.gather(
                2, actions[:, None, None].expand(-1, probabilities.shape[1], 1)
            ).squeeze(2))
        if shallow_rows.numel():
            selected = self.history.select(histories, shallow_rows)
            packed = selected[:, None] if selected.ndim == 1 else selected
            rows = torch.cat((packed, last_claim.index_select(0, shallow_rows)[:, None]), dim=1)
            unique, inverse = torch.unique(rows, dim=0, return_inverse=True)
            keys = [(actor, *row) for row in unique.cpu().tolist()]
            values = [None] * len(keys)
            missing = []
            for index, key in enumerate(keys):
                cached = self.call_averaging_cache.get(key)
                if cached is None:
                    missing.append(index)
                else:
                    values[index] = cached
                    self.call_averaging_cache.move_to_end(key)
            if missing:
                missing_rows = unique.index_select(
                    0, torch.tensor(missing, dtype=torch.long, device=self.device)
                )
                new_probabilities = self._all_hand_probabilities(
                    actor,
                    missing_rows[:, :-1].squeeze(1) if self.history.scalar else missing_rows[:, :-1],
                    missing_rows[:, -1],
                )
                for position, index in enumerate(missing):
                    value = new_probabilities[position].clone()
                    values[index] = value
                    if len(self.call_averaging_cache) >= self.call_averaging_cache_size:
                        self.call_averaging_cache.popitem(last=False)
                    self.call_averaging_cache[keys[index]] = value
            probabilities = torch.stack(values).index_select(0, inverse)
            actions = sampled_cols.index_select(0, shallow_rows)
            output.index_copy_(0, shallow_rows, probabilities.gather(
                2, actions[:, None, None].expand(-1, probabilities.shape[1], 1)
            ).squeeze(2))
        return output

    def clear_call_averaging_cache(self) -> None:
        self.call_averaging_cache.clear()

    def _all_hand_probabilities(self, actor: int, histories: torch.Tensor,
                                last_claim: torch.Tensor) -> torch.Tensor:
        hand_counts = self.hand_counts_by_player[actor]
        n = hand_counts.shape[0]
        output = []
        histories_per_batch = max(1, self.call_averaging_row_cap // n)
        for start in range(0, len(last_claim), histories_per_batch):
            end = min(start + histories_per_batch, len(last_claim))
            history = self.history.features(self.history.select(histories, torch.arange(start, end, device=self.device)))
            base = torch.cat((hand_counts[None, :, :].expand(end - start, -1, -1),
                              history[:, None, :].expand(-1, n, -1)), dim=2)
            features = self.encoder.extend_torch(base.reshape(-1, self.encoder.base_input_dim))
            mask = self.legal_masks.index_select(0, last_claim[start:end] + 1)
            _, probabilities = self._regrets_and_strategy(actor, features,
                mask[:, None, :].expand(-1, n, -1).reshape(-1, self.action_dim))
            probabilities = probabilities.reshape(end - start, n, self.action_dim)
            output.append(probabilities)
        return torch.cat(output, dim=0)

    def _regrets_and_strategy(
        self,
        actor: int,
        features: torch.Tensor,
        legal_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.inference_mode():
            with self.trainer._inference_autocast():
                limit = int(getattr(self.trainer, 'traversal_inference_rows', 0))
                if limit > 0 and len(features) > limit:
                    values = torch.cat([self.trainer.regret_values_tensor(actor, chunk)
                                        for chunk in features.split(limit)], dim=0)
                else:
                    values = self.trainer.regret_values_tensor(actor, features)
            values = values.float()
            positive = torch.relu(values) * legal_mask
            totals = positive.sum(dim=1, keepdim=True)
            matched = positive / totals.clamp_min(1e-8)
            fallback = legal_mask / legal_mask.sum(
                dim=1,
                keepdim=True,
            ).clamp_min(1)
            strategy = torch.where(totals > 0.0, matched, fallback)
        return values, strategy

    @staticmethod
    def _top_one_plus_tail(
        strategy: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row_count = strategy.shape[0]
        rows = torch.arange(row_count, device=strategy.device)
        top_cols = strategy.argmax(dim=1)
        top_weights = strategy.gather(1, top_cols[:, None]).squeeze(1)
        remainder = strategy.clone()
        remainder[rows, top_cols] = 0.0
        tail_weights = remainder.sum(dim=1)
        sampling_weights = remainder
        sampling_weights[rows[tail_weights <= 0], top_cols[tail_weights <= 0]] = 1.0
        tail_cols = torch.multinomial(sampling_weights, 1).squeeze(1)
        tail_rows = rows[tail_weights > 0]
        return (
            torch.cat((rows, tail_rows)),
            torch.cat((top_cols, tail_cols[tail_rows])),
            torch.cat((top_weights, tail_weights[tail_rows])),
        )

    def _claim_edges(
        self,
        legal_mask: torch.Tensor,
        regret_values: torch.Tensor,
        histories: torch.Tensor,
        traverser_decision: int,
        deal_idx: torch.Tensor | None = None,
        p1_counts: torch.Tensor | None = None,
        p2_counts: torch.Tensor | None = None,
        call_values: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        int,
    ]:
        claim_legal = legal_mask[:, 1:self.k + 1]
        full_edge_count = claim_legal.sum()
        scheduled_sample_count = self._scheduled_action_sample_count(
            traverser_decision,
        )
        if (
            (
                scheduled_sample_count is None
                and self.action_sample_fraction is None
            )
            or (self.action_full_first and traverser_decision == 0)
        ):
            edges = claim_legal.nonzero(as_tuple=False)
            return (
                edges[:, 0],
                edges[:, 1],
                torch.ones(
                    len(edges),
                    dtype=torch.float32,
                    device=self.device,
                ),
                full_edge_count,
                full_edge_count,
            )

        legal_counts = claim_legal.sum(dim=1)
        if self.action_sample_fraction is not None:
            sample_counts = torch.ceil(
                legal_counts.float() * self.action_sample_fraction
            ).long()
        else:
            sample_counts = torch.full_like(
                legal_counts,
                scheduled_sample_count,
            )
        sample_counts = torch.minimum(
            sample_counts.clamp_min(self.action_min_sample_count if self.action_sample_fraction is not None else 1),
            legal_counts,
        )

        if self.action_priority_count:
            priority_counts = torch.minimum(
                torch.full_like(
                    legal_counts,
                    self.action_priority_count,
                ),
                sample_counts,
            )
            priority_scores = regret_values[:, 1:self.k + 1].masked_fill(
                ~claim_legal,
                -torch.inf,
            )
            priority_order = priority_scores.argsort(
                dim=1,
                descending=True,
            )
            priority_rank = priority_order.argsort(dim=1)
            priority_mask = claim_legal & (
                priority_rank < priority_counts[:, None]
            )

            if self.q_priority_count and self.action_value_model is not None:
                if deal_idx is None or p1_counts is None or p2_counts is None:
                    raise ValueError("Q-guided expansion requires dealt hands")
                q_scores = self._learned_action_values(
                    deal_idx, histories, p1_counts, p2_counts,
                )[:, 1:self.k + 1].masked_fill(~(claim_legal & ~priority_mask), -torch.inf)
                q_order = q_scores.argsort(dim=1, descending=True)
                q_rank = q_order.argsort(dim=1)
                q_counts = torch.minimum(
                    torch.full_like(legal_counts, self.q_priority_count),
                    sample_counts - priority_counts,
                )
                priority_mask |= claim_legal & ~priority_mask & (q_rank < q_counts[:, None])
                priority_counts += q_counts

            random_counts = sample_counts - priority_counts
            random_eligible = claim_legal & ~priority_mask
            if self.action_risk_model is not None:
                if deal_idx is None or p1_counts is None or p2_counts is None:
                    raise ValueError("Risk-guided expansion needs both dealt hands")
                risk_inputs = torch.cat((
                    p1_counts.index_select(0, deal_idx),
                    p2_counts.index_select(0, deal_idx),
                    self.history.features(histories),
                ), dim=1)
                with torch.inference_mode():
                    risks = torch.nn.functional.softplus(self.action_risk_model(risk_inputs).float()[:, 1:self.k + 1])
                    if self.action_risk_selection_mode in {"decision", "frontier"}:
                        if self.action_value_model is None:
                            raise ValueError("Decision-aware risk selection requires Q")
                        if call_values is None:
                            raise ValueError("Decision-aware risk selection requires exact call values")
                        action_values = self.action_value_model(risk_inputs).float()
                        call_value = torch.where(
                            legal_mask[:, 0], call_values,
                            torch.full_like(call_values, -torch.inf),
                        )
                        best_value = torch.maximum(
                            action_values[:, 1:self.k + 1].masked_fill(~claim_legal, -torch.inf)
                            .max(dim=1).values,
                            call_value,
                        )
                        gap = best_value[:, None] - action_values[:, 1:self.k + 1]
                        if self.action_risk_selection_mode == "decision":
                            random_counts = decision_aware_optional_counts(
                                random_counts, random_eligible, gap, risks,
                                traverser_decision,
                            )
                        risks = decision_aware_risk(
                            risks, action_values[:, 1:self.k + 1], claim_legal, call_value,
                        )
                risk_inclusion = risk_inclusion_probabilities(
                    risks, random_eligible, random_counts,
                )
                random_mask = fixed_size_sample(risk_inclusion, self.action_risk_generator)
                inclusion_matrix = torch.where(
                    priority_mask, torch.ones_like(risk_inclusion), risk_inclusion,
                ).to(regret_values.dtype)
            else:
                random_scores = self._sample_scores(
                    random_eligible,
                    histories,
                    traverser_decision,
                )
                random_order = random_scores.argsort(dim=1, descending=True)
                random_rank = random_order.argsort(dim=1)
                random_mask = random_eligible & (
                    random_rank < random_counts[:, None]
                )
                remaining_counts = legal_counts - priority_counts
                random_inclusion = (
                    random_counts.float()
                    / remaining_counts.clamp_min(1).float()
                )
                inclusion_matrix = torch.where(
                    priority_mask,
                    torch.ones_like(priority_scores),
                    random_inclusion[:, None].expand_as(priority_scores),
                )
            sampled_mask = priority_mask | random_mask
        else:
            scores = self._sample_scores(
                claim_legal,
                histories,
                traverser_decision,
            )
            order = scores.argsort(dim=1, descending=True)
            rank = order.argsort(dim=1)
            sampled_mask = claim_legal & (rank < sample_counts[:, None])
            inclusion_by_row = (
                sample_counts.float() / legal_counts.clamp_min(1).float()
            )
            inclusion_matrix = inclusion_by_row[:, None].expand_as(scores)

        edges = sampled_mask.nonzero(as_tuple=False)
        parent_rows = edges[:, 0]
        claim_ids = edges[:, 1]
        inclusion = inclusion_matrix[parent_rows, claim_ids]
        return (
            parent_rows,
            claim_ids,
            inclusion,
            full_edge_count,
            int(len(edges)),
        )

    def _sample_scores(
        self,
        eligible: torch.Tensor,
        histories: torch.Tensor,
        traverser_decision: int,
    ) -> torch.Tensor:
        if self.action_sample_mode == "random":
            return torch.rand(
                eligible.shape,
                dtype=torch.float32,
                device=self.device,
            ).masked_fill(~eligible, -1.0)

        modulus = 2_147_483_647
        claim_ids = torch.arange(
            eligible.shape[1],
            dtype=torch.long,
            device=self.device,
        )
        history_words = histories.long()
        if history_words.ndim == 1:
            history_codes = torch.remainder(history_words, modulus)
        else:
            word_ids = torch.arange(
                history_words.shape[1],
                dtype=torch.long,
                device=self.device,
            )
            word_mix = torch.remainder(
                (word_ids + 1) * 1_000_003,
                modulus,
            )
            history_codes = torch.remainder(
                (torch.remainder(history_words, modulus) * word_mix).sum(dim=1),
                modulus,
            )
        history_codes = history_codes.unsqueeze(1)
        mixed = torch.remainder(
            history_codes * 1_103_515_245
            + claim_ids.unsqueeze(0) * 97_531
            + int(traverser_decision) * 17_389
            + int(self.trainer.iteration) * 7_919,
            modulus,
        )
        scores = mixed.float() / float(modulus)
        return scores.masked_fill(~eligible, -1.0)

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
        row = torch.arange(
            len(last_claim),
            dtype=torch.long,
            device=self.device,
        )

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

    def _stream_profile_row(
        self,
        profile_by_depth: Dict[int, Dict[str, object]],
        depth: int,
        actor: int,
        traverser: int,
    ) -> Dict[str, object]:
        row = profile_by_depth.get(depth)
        if row is None:
            row = {
                "depth": depth,
                "actor": actor,
                "traverser": traverser,
                "calls": 0,
                "active_rows_in": 0,
                "active_rows_out": 0,
                "peak_rows": 0,
                "traverser_claim_edges_full": 0,
                "traverser_claim_edges_expanded": 0,
                "edge_chunks": 0,
                "row_splits": 0,
                "opponent_continuations": 0,
                "regret_records": 0,
                "strategy_records": 0,
            }
            profile_by_depth[depth] = row
        return row

    def _run_traversals_streaming(
        self,
        traverser: int,
        batch_size: int,
        *,
        profile: bool,
        commit_records: bool,
    ) -> Dict[str, object]:
        if profile and self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        p1_counts, p2_counts, total_counts = self._sample_deals(batch_size)
        highest = self.exact_payoffs.highest(total_counts) if self.exact_payoffs is not None else None
        current_deal = torch.arange(
            batch_size,
            dtype=torch.long,
            device=self.device,
        )
        current_history = self.history.zeros(batch_size)
        current_last = torch.full(
            (batch_size,),
            -1,
            dtype=torch.long,
            device=self.device,
        )
        current_path_probability = torch.ones(
            batch_size,
            dtype=torch.float32,
            device=self.device,
        )
        regret_accumulator = _DeviceRecordAccumulator(
            self.trainer,
            self.trainer.regret_buffers[traverser],
            self.trainer.regret_validation_buffers[traverser],
            flush_size=self.trainer.traversal_record_flush_size,
            commit_records=commit_records,
        )
        strategy_accumulator = None
        if self.trainer.use_strategy_network:
            strategy_actor = 1 - traverser
            strategy_accumulator = _DeviceRecordAccumulator(
                self.trainer,
                self.trainer.strategy_buffers[strategy_actor],
                self.trainer.strategy_validation_buffers[strategy_actor],
                flush_size=self.trainer.traversal_record_flush_size,
                commit_records=commit_records,
            )

        profile_by_depth: Dict[int, Dict[str, object]] = {}
        stats: Dict[str, float | int] = {
            "full_claim_edges": 0,
            "sampled_claim_edges": 0,
            "regret_weight_sum": 0.0,
            "regret_weight_square_sum": 0.0,
            "regret_weight_count": 0,
            "max_regret_weight": 0.0,
            "peak_rows": batch_size,
            "edge_chunks": 0,
            "row_splits": 0,
        }
        live_budget = self.trainer.traversal_live_row_budget

        def update_peak(rows: int) -> None:
            stats["peak_rows"] = max(int(stats["peak_rows"]), int(rows))

        def evaluate_frontier(
            depth: int,
            deal_idx: torch.Tensor,
            histories: torch.Tensor,
            last_claim: torch.Tensor,
            path_probability: torch.Tensor,
        ) -> torch.Tensor:
            rows = self.history.rows(histories)
            if rows == 0:
                return torch.empty(0, dtype=torch.float32, device=self.device)
            update_peak(rows)

            if live_budget is not None and rows > live_budget:
                values: List[torch.Tensor] = []
                for start in range(0, rows, live_budget):
                    end = min(start + live_budget, rows)
                    idx = torch.arange(
                        start,
                        end,
                        dtype=torch.long,
                        device=self.device,
                    )
                    values.append(
                        evaluate_frontier(
                            depth,
                            deal_idx.index_select(0, idx),
                            self.history.select(histories, idx),
                            last_claim.index_select(0, idx),
                            path_probability.index_select(0, idx),
                        )
                    )
                stats["row_splits"] = int(stats["row_splits"]) + 1
                if profile:
                    actor = depth & 1
                    row = self._stream_profile_row(
                        profile_by_depth,
                        depth,
                        actor,
                        traverser,
                    )
                    row["row_splits"] = int(row["row_splits"]) + 1
                return torch.cat(values, dim=0)

            actor = depth & 1
            if profile:
                row = self._stream_profile_row(
                    profile_by_depth,
                    depth,
                    actor,
                    traverser,
                )
                row["calls"] = int(row["calls"]) + 1
                row["active_rows_in"] = int(row["active_rows_in"]) + rows
                row["peak_rows"] = max(int(row["peak_rows"]), rows)

            features = self._features(
                actor,
                deal_idx,
                histories,
                p1_counts,
                p2_counts,
            )
            legal_mask = self.legal_masks.index_select(0, last_claim + 1)
            regret_values, strategy = self._regrets_and_strategy(
                actor,
                features,
                legal_mask,
            )
            terminal_values = self._terminal_values(
                last_claim,
                deal_idx,
                caller=actor,
                traverser=traverser,
                total_counts=total_counts,
            )
            exact_values = (
                self.exact_payoffs.values(highest, last_claim, deal_idx,
                                          actor=actor, traverser=traverser)
                if highest is not None else None
            )
            if actor != traverser:
                sampled_cols = torch.multinomial(strategy, 1).squeeze(1)
                continues = (sampled_cols > 0) & (sampled_cols <= self.k)
                if exact_values is not None:
                    terminal_values = torch.where(sampled_cols == self.k + 1, exact_values, terminal_values)
                parent_rows = continues.nonzero(as_tuple=False).squeeze(1)
                values = terminal_values.clone()
                if parent_rows.numel():
                    claim_ids = sampled_cols.index_select(0, parent_rows) - 1
                    child_values = evaluate_frontier(
                        depth + 1,
                        deal_idx.index_select(0, parent_rows),
                        self.history.append(
                            self.history.select(histories, parent_rows),
                            claim_ids,
                        ),
                        claim_ids,
                        path_probability.index_select(0, parent_rows),
                    )
                    values[continues] = child_values
                if strategy_accumulator is not None:
                    iteration_weight = self.trainer._strategy_record_weight()
                    strategy_accumulator.append(
                        features,
                        strategy,
                        legal_mask,
                        path_probability.clamp_min(1e-12).reciprocal()
                        * iteration_weight,
                    )
                if profile:
                    row["opponent_continuations"] = (
                        int(row["opponent_continuations"]) + int(parent_rows.numel())
                    )
                    row["strategy_records"] = (
                        int(row["strategy_records"]) + int(features.shape[0])
                    )
                    row["active_rows_out"] = (
                        int(row["active_rows_out"]) + int(parent_rows.numel())
                    )
                return values

            (
                parent_rows,
                claim_ids,
                child_inclusion,
                layer_full_edges,
                layer_sampled_edges,
            ) = self._claim_edges(
                legal_mask,
                regret_values,
                histories,
                (depth - traverser) // 2,
            )
            full_edges = int(layer_full_edges.item())
            sampled_edges = int(layer_sampled_edges)
            stats["full_claim_edges"] = int(stats["full_claim_edges"]) + full_edges
            stats["sampled_claim_edges"] = (
                int(stats["sampled_claim_edges"]) + sampled_edges
            )

            if self.action_baseline == "call":
                baseline_values = torch.where(
                    legal_mask[:, 0],
                    terminal_values,
                    torch.zeros_like(terminal_values),
                )
            else:
                baseline_values = torch.zeros_like(terminal_values)
            action_values = baseline_values[:, None] * legal_mask
            call_legal = legal_mask[:, 0]
            action_values[call_legal, 0] = terminal_values[call_legal]
            if exact_values is not None:
                action_values[:, self.k + 1] = exact_values * legal_mask[:, self.k + 1]

            edge_count = int(parent_rows.numel())
            chunk_size = (
                self.trainer.traverser_action_chunk_size
                or self.trainer.traversal_live_row_budget
                or max(edge_count, 1)
            )
            if edge_count:
                for start in range(0, edge_count, chunk_size):
                    end = min(start + chunk_size, edge_count)
                    edge_idx = torch.arange(
                        start,
                        end,
                        dtype=torch.long,
                        device=self.device,
                    )
                    chunk_parent_rows = parent_rows.index_select(0, edge_idx)
                    chunk_claim_ids = claim_ids.index_select(0, edge_idx)
                    chunk_inclusion = child_inclusion.index_select(0, edge_idx)
                    child_values = evaluate_frontier(
                        depth + 1,
                        deal_idx.index_select(0, chunk_parent_rows),
                        self.history.append(
                            self.history.select(histories, chunk_parent_rows),
                            chunk_claim_ids,
                        ),
                        chunk_claim_ids,
                        path_probability.index_select(0, chunk_parent_rows)
                        * chunk_inclusion,
                    )
                    child_baselines = baseline_values.index_select(
                        0,
                        chunk_parent_rows,
                    )
                    action_values[
                        chunk_parent_rows,
                        chunk_claim_ids + 1,
                    ] = child_baselines + (
                        child_values - child_baselines
                    ) / chunk_inclusion
                    stats["edge_chunks"] = int(stats["edge_chunks"]) + 1

            node_values = (strategy * action_values).sum(dim=1)
            instant_regret = (action_values - node_values[:, None]) * legal_mask
            targets = self.trainer.make_regret_record(
                regret_values, instant_regret, legal_mask
            )
            weights = path_probability.clamp_min(1e-12).reciprocal()
            regret_accumulator.append(
                features,
                targets,
                legal_mask,
                weights,
            )
            stats["regret_weight_sum"] = (
                float(stats["regret_weight_sum"]) + float(weights.sum().item())
            )
            stats["regret_weight_square_sum"] = (
                float(stats["regret_weight_square_sum"])
                + float(weights.square().sum().item())
            )
            stats["regret_weight_count"] = (
                int(stats["regret_weight_count"]) + int(weights.numel())
            )
            stats["max_regret_weight"] = max(
                float(stats["max_regret_weight"]),
                float(weights.max().item()) if weights.numel() else 0.0,
            )

            if profile:
                row["traverser_claim_edges_full"] = (
                    int(row["traverser_claim_edges_full"]) + full_edges
                )
                row["traverser_claim_edges_expanded"] = (
                    int(row["traverser_claim_edges_expanded"]) + sampled_edges
                )
                row["edge_chunks"] = int(row["edge_chunks"]) + (
                    (edge_count + chunk_size - 1) // chunk_size
                    if edge_count
                    else 0
                )
                row["regret_records"] = (
                    int(row["regret_records"]) + int(features.shape[0])
                )
                row["active_rows_out"] = (
                    int(row["active_rows_out"]) + int(edge_count)
                )
            return node_values

        root_values = evaluate_frontier(
            0,
            current_deal,
            current_history,
            current_last,
            current_path_probability,
        )
        regret_accumulator.flush()
        if strategy_accumulator is not None:
            strategy_accumulator.flush()

        result: Dict[str, object] = {
            "regret_records": regret_accumulator.count,
            "strategy_records": (
                strategy_accumulator.count
                if strategy_accumulator is not None else 0
            ),
            "full_claim_edges": int(stats["full_claim_edges"]),
            "sampled_claim_edges": int(stats["sampled_claim_edges"]),
            "regret_weight_sum": float(stats["regret_weight_sum"]),
            "regret_weight_square_sum": float(stats["regret_weight_square_sum"]),
            "regret_weight_count": int(stats["regret_weight_count"]),
            "max_regret_weight": float(stats["max_regret_weight"]),
            "streamed_edge_chunks": int(stats["edge_chunks"]),
            "streamed_row_splits": int(stats["row_splits"]),
        }
        if profile:
            result["depth_profile"] = list(profile_by_depth.values())
            result["peak_rows"] = int(stats["peak_rows"])
            result["root_values"] = root_values.detach().cpu()
            result["peak_allocated_bytes"] = (
                int(torch.cuda.max_memory_allocated(self.device))
                if self.device.type == "cuda"
                else 0
            )
            result["peak_reserved_bytes"] = (
                int(torch.cuda.max_memory_reserved(self.device))
                if self.device.type == "cuda"
                else 0
            )
        return result

    def run_traversals(
        self,
        traverser: int,
        batch_size: int,
        *,
        profile: bool = False,
        commit_records: bool = True,
        suffix_repeats: int = 1,
    ) -> Dict[str, object]:
        if suffix_repeats not in (1, 2):
            raise ValueError("suffix_repeats must be 1 or 2")
        frozen_prefix = getattr(self.trainer, "frozen_prefix", None)
        hybrid = getattr(self.trainer, "hybrid_p2", None)
        if self.spec.allow_exact and (frozen_prefix is not None or hybrid is not None):
            raise NotImplementedError("Exact is not yet supported with frozen-prefix or hybrid traversal")
        if frozen_prefix is not None and (self.call_averaging or self.trainer.traversal_streaming or suffix_repeats != 1):
            raise ValueError("Frozen prefix requires ordinary nonstreamed sampled traversals")
        if self.call_averaging_opportunities is not None:
            self.call_averaging_max_depth = 2 * self.call_averaging_opportunities - traverser
        if self.trainer.traversal_streaming:
            if suffix_repeats != 1:
                raise ValueError("suffix repeats require nonstreamed traversal")
            return self._run_traversals_streaming(
                traverser,
                batch_size,
                profile=profile,
                commit_records=commit_records,
            )

        use_cuda_events = profile and self.device.type == "cuda"
        if use_cuda_events:
            torch.cuda.reset_peak_memory_stats(self.device)
        depth_profile: List[Dict[str, object]] = []
        profile_by_depth: Dict[int, Dict[str, object]] = {}

        p1_counts, p2_counts, total_counts = self._sample_deals(batch_size)
        highest = self.exact_payoffs.highest(total_counts) if self.exact_payoffs is not None else None
        current_deal = torch.arange(
            batch_size,
            dtype=torch.long,
            device=self.device,
        )
        current_history = self.history.zeros(batch_size)
        current_last = torch.full(
            (batch_size,),
            -1,
            dtype=torch.long,
            device=self.device,
        )
        current_path_probability = torch.ones(
            batch_size,
            dtype=torch.float32,
            device=self.device,
        )
        record_rows = (
            torch.ones(batch_size, dtype=torch.bool, device=self.device)
            if suffix_repeats == 2 else None
        )
        if self.call_averaging:
            own_counts = p1_counts if traverser == 0 else p2_counts
            current_posterior = self.opponent_prior_by_player[traverser].index_select(
                0, self._hand_ids(own_counts, traverser))

        layers: List[Dict[str, torch.Tensor | int | str]] = []
        strategy_features: List[torch.Tensor] = []
        strategy_targets: List[torch.Tensor] = []
        strategy_masks: List[torch.Tensor] = []
        strategy_path_probabilities: List[torch.Tensor] = []
        full_claim_edges = torch.zeros(
            (),
            dtype=torch.long,
            device=self.device,
        )
        sampled_claim_edges = torch.zeros(
            (),
            dtype=torch.long,
            device=self.device,
        )
        opponent_full_edges = torch.zeros((), dtype=torch.long, device=self.device)
        opponent_expanded_edges = torch.zeros((), dtype=torch.long, device=self.device)
        peak_frontier_rows = batch_size
        total_frontier_rows = 0

        for depth in range(self.k + 1):
            frontier_rows = self.history.rows(current_history)
            if frontier_rows == 0:
                break
            peak_frontier_rows = max(peak_frontier_rows, frontier_rows)
            total_frontier_rows += frontier_rows

            forward_start = None
            forward_end = None
            cpu_forward_start = 0.0
            if use_cuda_events:
                forward_start = torch.cuda.Event(enable_timing=True)
                forward_end = torch.cuda.Event(enable_timing=True)
                forward_start.record()
            elif profile:
                cpu_forward_start = time.perf_counter()

            actor = depth & 1
            profile_row: Dict[str, object] | None = None
            if profile:
                profile_row = {
                    "depth": depth,
                    "actor": actor,
                    "traverser": traverser,
                    "active_rows_in": self.history.rows(current_history),
                    "traverser_claim_edges_full": 0,
                    "traverser_claim_edges_expanded": 0,
                    "opponent_continuations": 0,
                    "regret_records": 0,
                    "strategy_records": 0,
                    "backup_s": 0.0,
                }
            features = self._features(
                actor,
                current_deal,
                current_history,
                p1_counts,
                p2_counts,
            )
            legal_mask = self.legal_masks.index_select(0, current_last + 1)
            if frozen_prefix is not None and frozen_prefix.is_fixed(depth):
                # Fixed actions are chance events in the restricted game.
                # A prefix can fix one player's actions only. Fixed actions
                # contribute no regrets or average records for either seat.
                strategy = frozen_prefix.probs(features, depth)
                cols = torch.multinomial(strategy, 1).squeeze(1)
                continues = cols > 0
                rows = continues.nonzero(as_tuple=True)[0]
                positions = torch.zeros_like(cols)
                positions[rows] = torch.arange(len(rows), device=self.device)
                layers.append(dict(kind="opponent", depth=depth,
                    terminal_values=self._terminal_values(current_last, current_deal,
                        caller=actor, traverser=traverser, total_counts=total_counts),
                    continues=continues, child_positions=positions,
                    expected_baseline=None, sampled_baseline=None))
                current_deal = current_deal[rows]
                current_history = self.history.append(self.history.select(current_history, rows), cols[rows]-1)
                current_last = cols[rows]-1
                current_path_probability = current_path_probability[rows]
                if profile_row is not None:
                    profile_row.update(active_rows_out=len(rows), frozen_prefix=True,
                                       opponent_continuations=len(rows))
                    if use_cuda_events:
                        forward_end.record()
                        profile_row["forward_events"] = (forward_start, forward_end)
                    else:
                        profile_row["forward_s"] = time.perf_counter()-cpu_forward_start
                    depth_profile.append(profile_row)
                    profile_by_depth[depth] = profile_row
                continue
            if hybrid is not None and hybrid.handles(depth):
                regret_values, strategy = hybrid.values_strategy(features, depth, legal_mask)
            else:
                regret_values, strategy = self._regrets_and_strategy(actor, features, legal_mask)
            if (frozen_prefix is not None and self.trainer.iteration == 1
                    and not (hybrid is not None and hybrid.handles(depth))):
                # A fresh run's first simultaneous update starts from B's
                # behaviour, with ZERO inherited cumulative regrets.
                seed_models = getattr(self.trainer, "suffix_seed_models", None)
                if seed_models is not None:
                    regret_values = torch.zeros_like(regret_values)
                    with torch.no_grad():
                        strategy = torch.softmax(seed_models[actor](features).masked_fill(~legal_mask, -torch.inf),1)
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
            if (self.call_averaging and actor == traverser and
                    (self.call_averaging_max_depth is None or depth <= self.call_averaging_max_depth)):
                terminal_values = self._averaged_call_values(
                    traverser, actor, current_last, current_deal, own_counts, current_posterior
                )
                if exact_values is not None:
                    exact_values = self._averaged_exact_values(
                        traverser, actor, current_last, current_deal, own_counts, current_posterior
                    )

            if actor == traverser:
                (
                    parent_rows,
                    claim_ids,
                    child_inclusion,
                    layer_full_edges,
                    layer_sampled_edges,
                ) = self._claim_edges(
                    legal_mask,
                    regret_values,
                    current_history,
                    (frozen_prefix.learned_decision_index(depth) if frozen_prefix is not None
                     else (depth - traverser) // 2),
                    current_deal,
                    p1_counts,
                    p2_counts,
                    terminal_values,
                )
                full_claim_edges += layer_full_edges
                sampled_claim_edges += layer_sampled_edges
                original_edge_count = parent_rows.numel()
                if suffix_repeats == 2 and parent_rows.numel():
                    extra_edges = record_rows.index_select(0, parent_rows).nonzero(as_tuple=False).squeeze(1)
                    extra_parents = parent_rows.index_select(0, extra_edges)
                    extra_claims = claim_ids.index_select(0, extra_edges)
                    extra_inclusion = child_inclusion.index_select(0, extra_edges)
                    primary_child = torch.cat((record_rows.index_select(0, parent_rows),
                                               torch.zeros_like(extra_edges, dtype=torch.bool)))
                    parent_rows = torch.cat((parent_rows, extra_parents))
                    claim_ids = torch.cat((claim_ids, extra_claims))
                    child_inclusion = torch.cat((child_inclusion, extra_inclusion))
                    sampled_claim_edges += extra_edges.numel()
                else:
                    primary_child = None
                action_value_record = None
                if getattr(self.trainer, "_action_value_records", None) is not None and parent_rows.numel():
                    record_count = min(
                        int(parent_rows.numel()),
                        action_value_record_budget(
                            int(getattr(self.trainer, "action_value_record_limit_per_layer", 512)),
                            batch_size, int(getattr(self.trainer, "action_value_record_reference_batch", 0)),
                        ),
                    )
                    record_edges = torch.randint(
                        parent_rows.numel(), (record_count,), device=self.device
                    )
                    record_parents = parent_rows.index_select(0, record_edges)
                    record_deals = current_deal.index_select(0, record_parents)
                    record_inputs = torch.cat((
                        p1_counts.index_select(0, record_deals),
                        p2_counts.index_select(0, record_deals),
                        self.history.features(self.history.select(current_history, record_parents)),
                    ), dim=1)
                    action_value_record = (
                        record_edges, record_inputs, claim_ids.index_select(0, record_edges) + 1
                    )
                if self.action_baseline == "learned":
                    baseline_values = self._learned_action_values(
                        current_deal, current_history, p1_counts, p2_counts
                    ) * legal_mask
                elif self.action_baseline == "call":
                    baseline_call = torch.where(
                        legal_mask[:, 0],
                        terminal_values,
                        torch.zeros_like(terminal_values),
                    )
                    baseline_values = baseline_call[:, None] * legal_mask
                else:
                    baseline_values = torch.zeros_like(regret_values)
                layers.append(
                    {
                        "kind": "traverser",
                        "depth": depth,
                        "features": features,
                        "legal_mask": legal_mask,
                        "regret_values": regret_values,
                        "strategy": strategy,
                        "call_values": terminal_values,
                        "exact_values": exact_values,
                        "baseline_values": baseline_values,
                        "child_parent_rows": parent_rows,
                        "child_cols": claim_ids + 1,
                        "child_inclusion": child_inclusion,
                        "action_value_record": action_value_record,
                        "path_probability": current_path_probability,
                        "record_rows": record_rows,
                        "suffix_repeats": suffix_repeats,
                        "original_edge_count": original_edge_count,
                    }
                )
                if profile_row is not None:
                    profile_row["traverser_claim_edges_full_tensor"] = (
                        layer_full_edges
                    )
                    profile_row["traverser_claim_edges_expanded"] = int(
                        layer_sampled_edges
                    )
                    profile_row["regret_records"] = int(features.shape[0])

                current_deal = current_deal.index_select(0, parent_rows)
                if (self.call_averaging and
                        (self.call_averaging_max_depth is None or depth < self.call_averaging_max_depth)):
                    current_posterior = current_posterior.index_select(0, parent_rows)
                elif self.call_averaging:
                    current_posterior = None
                current_history = self.history.append(
                    self.history.select(current_history, parent_rows),
                    claim_ids,
                )
                current_last = claim_ids
                current_path_probability = (
                    current_path_probability.index_select(0, parent_rows)
                    * child_inclusion
                )
                if suffix_repeats == 2:
                    record_rows = primary_child
                if profile_row is not None:
                    profile_row["active_rows_out"] = self.history.rows(
                        current_history
                    )
                    profile_row["allocated_bytes"] = int(
                        torch.cuda.memory_allocated(self.device)
                    ) if self.device.type == "cuda" else 0
                    profile_row["reserved_bytes"] = int(
                        torch.cuda.memory_reserved(self.device)
                    ) if self.device.type == "cuda" else 0
                    if use_cuda_events:
                        forward_end.record()
                        profile_row["forward_events"] = (
                            forward_start,
                            forward_end,
                        )
                    else:
                        profile_row["forward_s"] = (
                            time.perf_counter() - cpu_forward_start
                        )
                    depth_profile.append(profile_row)
                    profile_by_depth[depth] = profile_row
                continue

            if hybrid is not None and hybrid.handles(depth):
                if commit_records:
                    hybrid.add_average(features, depth, strategy,
                        current_path_probability.clamp_min(1e-12).reciprocal()
                        * self.trainer._strategy_record_weight())
            elif self.trainer.use_strategy_network:
                strategy_features.append(features if record_rows is None else features[record_rows])
                strategy_targets.append(strategy if record_rows is None else strategy[record_rows])
                strategy_masks.append(legal_mask if record_rows is None else legal_mask[record_rows])
                strategy_path_probabilities.append(
                    current_path_probability if record_rows is None
                    else current_path_probability[record_rows]
                )
            opponent_full_edges += legal_mask.sum()

            if self.opponent_action_mode in {"top_one_plus_tail", "sample_two"}:
                if self.opponent_action_mode == "top_one_plus_tail":
                    branch_parents, branch_cols, branch_weights = self._top_one_plus_tail(strategy)
                else:
                    opponent_budgets = torch.full(
                        (strategy.shape[0],), 2, dtype=torch.long, device=self.device,
                    )
                    inclusion = policy_inclusion_probabilities(
                        strategy, legal_mask, opponent_budgets,
                    )
                    selected = fixed_size_sample(inclusion)
                    branch_parents, branch_cols = selected.nonzero(as_tuple=True)
                    branch_weights = (
                        strategy[branch_parents, branch_cols]
                        / inclusion[branch_parents, branch_cols]
                    ).to(strategy.dtype)
                opponent_expanded_edges += branch_parents.numel()
                calls = (branch_cols == 0) | (branch_cols == self.k + 1)
                continues = ~calls
                child_parents = branch_parents[continues]
                child_cols = branch_cols[continues]
                child_weights = branch_weights[continues]
                branch_terminal_values = None
                if exact_values is not None:
                    terminal_parents = branch_parents[calls]
                    branch_terminal_values = torch.where(
                        branch_cols[calls] == 0,
                        terminal_values[terminal_parents], exact_values[terminal_parents])
                expected_baseline = call_baselines = child_baselines = None
                if self.opponent_action_value_baseline and self.action_value_model is not None:
                    baselines = -self._learned_action_values(
                        current_deal, current_history, p1_counts, p2_counts
                    ) * legal_mask
                    baselines[:, 0] = torch.where(
                        legal_mask[:, 0], terminal_values, torch.zeros_like(terminal_values)
                    )
                    if exact_values is not None:
                        baselines[:, self.k + 1] = exact_values * legal_mask[:, self.k + 1]
                    expected_baseline = (strategy * baselines).sum(dim=1)
                    branch_baselines = baselines[branch_parents, branch_cols]
                    call_baselines = branch_baselines[calls]
                    child_baselines = branch_baselines[continues]
                layers.append(
                    {
                        "kind": "opponent_split",
                        "depth": depth,
                        "terminal_values": terminal_values,
                        "call_parents": branch_parents[calls],
                        "branch_terminal_values": branch_terminal_values,
                        "call_weights": branch_weights[calls],
                        "expected_baseline": expected_baseline,
                        "call_baselines": call_baselines,
                        "child_parents": child_parents,
                        "child_weights": child_weights,
                        "child_baselines": child_baselines,
                    }
                )
                if profile_row is not None:
                    profile_row["opponent_continuations"] = int(child_parents.numel())
                    profile_row["strategy_records"] = int(features.shape[0])
                current_deal = current_deal.index_select(0, child_parents)
                current_history = self.history.append(
                    self.history.select(current_history, child_parents), child_cols - 1
                )
                current_last = child_cols - 1
                current_path_probability = (
                    current_path_probability.index_select(0, child_parents)
                    / child_weights
                )
                if record_rows is not None:
                    record_rows = record_rows.index_select(0, child_parents)
                if profile_row is not None:
                    profile_row["active_rows_out"] = self.history.rows(current_history)
                    profile_row["allocated_bytes"] = (
                        int(torch.cuda.memory_allocated(self.device))
                        if self.device.type == "cuda" else 0
                    )
                    profile_row["reserved_bytes"] = (
                        int(torch.cuda.memory_reserved(self.device))
                        if self.device.type == "cuda" else 0
                    )
                    if use_cuda_events:
                        forward_end.record()
                        profile_row["forward_events"] = (forward_start, forward_end)
                    else:
                        profile_row["forward_s"] = time.perf_counter() - cpu_forward_start
                    depth_profile.append(profile_row)
                    profile_by_depth[depth] = profile_row
                continue

            sampled_cols = torch.multinomial(strategy, 1).squeeze(1)
            opponent_expanded_edges += sampled_cols.numel()
            if (self.call_averaging and
                    (self.call_averaging_max_depth is None or depth < self.call_averaging_max_depth)):
                if self.call_averaging_max_depth is None:
                    likelihoods = self._opponent_action_likelihoods(
                        actor, current_history, current_last, sampled_cols
                    )
                    observed_posterior = current_posterior * likelihoods
                    observed_posterior = observed_posterior / observed_posterior.sum(
                        dim=1, keepdim=True
                    ).clamp_min(1e-30)
                    terminal_values = self._averaged_call_values(
                        traverser, actor, current_last, current_deal, own_counts, observed_posterior
                    )
                    if exact_values is not None:
                        exact_values = self._averaged_exact_values(
                            traverser, actor, current_last, current_deal, own_counts, observed_posterior
                        )
                else:
                    continuation_rows = ((sampled_cols > 0) & (sampled_cols <= self.k)).nonzero(
                        as_tuple=False).squeeze(1)
                    observed_posterior = current_posterior.index_select(0, continuation_rows)
                    if continuation_rows.numel():
                        likelihoods = self._opponent_action_likelihoods(
                            actor,
                            self.history.select(current_history, continuation_rows),
                            current_last.index_select(0, continuation_rows),
                            sampled_cols.index_select(0, continuation_rows),
                        )
                        observed_posterior = observed_posterior * likelihoods
                        observed_posterior = observed_posterior / observed_posterior.sum(
                            dim=1, keepdim=True
                        ).clamp_min(1e-30)
            opponent_expected_baseline = None
            opponent_sampled_baseline = None
            if self.opponent_action_value_baseline and self.action_value_model is not None:
                opponent_baselines = -self._learned_action_values(
                    current_deal, current_history, p1_counts, p2_counts
                ) * legal_mask
                opponent_baselines[:, 0] = torch.where(
                    legal_mask[:, 0], terminal_values, torch.zeros_like(terminal_values)
                )
                if exact_values is not None:
                    opponent_baselines[:, self.k + 1] = exact_values * legal_mask[:, self.k + 1]
                opponent_expected_baseline = (strategy * opponent_baselines).sum(dim=1)
                opponent_sampled_baseline = opponent_baselines.gather(
                    1, sampled_cols[:, None]
                ).squeeze(1)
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
                    "depth": depth,
                    "terminal_values": terminal_values,
                    "continues": continues,
                    "child_positions": child_positions,
                    "expected_baseline": opponent_expected_baseline,
                    "sampled_baseline": opponent_sampled_baseline,
                }
            )
            if profile_row is not None:
                profile_row["opponent_continuations"] = int(parent_rows.numel())
                profile_row["strategy_records"] = int(features.shape[0])

            claim_ids = sampled_cols.index_select(0, parent_rows) - 1
            current_deal = current_deal.index_select(0, parent_rows)
            if (self.call_averaging and
                    (self.call_averaging_max_depth is None or depth < self.call_averaging_max_depth)):
                current_posterior = (observed_posterior.index_select(0, parent_rows)
                                     if self.call_averaging_max_depth is None else observed_posterior)
            elif self.call_averaging:
                current_posterior = None
            current_history = self.history.append(
                self.history.select(current_history, parent_rows),
                claim_ids,
            )
            current_last = claim_ids
            current_path_probability = current_path_probability.index_select(
                0,
                parent_rows,
            )
            if record_rows is not None:
                record_rows = record_rows.index_select(0, parent_rows)
            if profile_row is not None:
                profile_row["active_rows_out"] = self.history.rows(
                    current_history
                )
                profile_row["allocated_bytes"] = int(
                    torch.cuda.memory_allocated(self.device)
                ) if self.device.type == "cuda" else 0
                profile_row["reserved_bytes"] = int(
                    torch.cuda.memory_reserved(self.device)
                ) if self.device.type == "cuda" else 0
                if use_cuda_events:
                    forward_end.record()
                    profile_row["forward_events"] = (
                        forward_start,
                        forward_end,
                    )
                else:
                    profile_row["forward_s"] = (
                        time.perf_counter() - cpu_forward_start
                    )
                depth_profile.append(profile_row)
                profile_by_depth[depth] = profile_row

        next_values: torch.Tensor | None = None
        regret_features: List[torch.Tensor] = []
        regret_targets: List[torch.Tensor] = []
        regret_masks: List[torch.Tensor] = []
        regret_weights: List[torch.Tensor] = []
        for layer in reversed(layers):
            backup_start = None
            backup_end = None
            cpu_backup_start = 0.0
            if use_cuda_events:
                backup_start = torch.cuda.Event(enable_timing=True)
                backup_end = torch.cuda.Event(enable_timing=True)
                backup_start.record()
            elif profile:
                cpu_backup_start = time.perf_counter()

            if layer["kind"] == "opponent_split":
                values = self._opponent_split_backup(
                    layer["terminal_values"], layer["call_parents"],
                    layer["call_weights"], layer["call_baselines"],
                    next_values, layer["child_parents"], layer["child_weights"],
                    layer["child_baselines"], layer["expected_baseline"],
                    layer["branch_terminal_values"],
                )
                next_values = values
                if profile:
                    row = profile_by_depth[int(layer["depth"])]
                    if use_cuda_events:
                        backup_end.record()
                        row["backup_events"] = (backup_start, backup_end)
                    else:
                        row["backup_s"] = time.perf_counter() - cpu_backup_start
                continue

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
                if layer["expected_baseline"] is not None:
                    values = self._opponent_sample_backup(
                        values, layer["expected_baseline"], layer["sampled_baseline"]
                    )
                next_values = values
                if profile:
                    row = profile_by_depth[int(layer["depth"])]
                    if use_cuda_events:
                        backup_end.record()
                        row["backup_events"] = (backup_start, backup_end)
                    else:
                        row["backup_s"] = time.perf_counter() - cpu_backup_start
                continue

            strategy = layer["strategy"]
            legal_mask = layer["legal_mask"]
            # Horvitz-Thompson action-value estimate. Unsampled actions retain
            # the baseline; sampled actions receive the inverse-inclusion
            # correction. With inclusion=1 this is exactly full expansion.
            baseline_values = layer["baseline_values"]
            action_values = baseline_values.clone()
            call_legal = legal_mask[:, 0]
            action_values[call_legal, 0] = layer["call_values"][call_legal]
            if layer["exact_values"] is not None:
                action_values[:, self.k + 1] = layer["exact_values"] * legal_mask[:, self.k + 1]
            child_parent_rows = layer["child_parent_rows"]
            if next_values is not None and next_values.numel():
                action_value_record = layer["action_value_record"]
                if action_value_record is not None:
                    record_edges, record_inputs, record_actions = action_value_record
                    self.trainer._action_value_records.append((
                        record_inputs.detach().cpu(),
                        record_actions.detach().cpu(),
                        next_values.index_select(0, record_edges).detach().cpu(),
                    ))
                child_baselines = baseline_values[
                    child_parent_rows, layer["child_cols"]
                ]
                if layer["suffix_repeats"] == 1:
                    action_values[
                        child_parent_rows,
                        layer["child_cols"],
                    ] = child_baselines + (
                        next_values - child_baselines
                    ) / layer["child_inclusion"]
                else:
                    corrections = (next_values - child_baselines) / layer["child_inclusion"]
                    correction_weights = torch.ones_like(corrections)
                    original_edge_count = layer["original_edge_count"]
                    repeated = layer["record_rows"].index_select(0, child_parent_rows[:original_edge_count])
                    correction_weights[:original_edge_count] = torch.where(
                        repeated, 0.5, 1.0
                    )
                    correction_weights[original_edge_count:] = 0.5
                    flat_indices = child_parent_rows * action_values.shape[1] + layer["child_cols"]
                    action_values.view(-1).index_add_(0, flat_indices, corrections * correction_weights)

            node_values = (strategy * action_values).sum(dim=1)
            instant_regret = (action_values - node_values[:, None]) * legal_mask
            if hybrid is not None and hybrid.handles(int(layer['depth'])):
                if commit_records:
                    hybrid.add_regrets(layer['features'], int(layer['depth']),
                                       instant_regret, layer['path_probability'])
                next_values = node_values
                continue
            noise_records = getattr(self.trainer, "_noise_records", None)
            if noise_records is not None:
                noise_records.append((
                    traverser,
                    layer["features"][:, :self.encoder.base_input_dim].detach().cpu(),
                    instant_regret.detach().cpu(),
                    legal_mask.detach().cpu(),
                ))
            targets = self.trainer.make_regret_record(
                layer["regret_values"], instant_regret, legal_mask
            )
            selected_rows = layer["record_rows"]
            regret_features.append(
                layer["features"] if selected_rows is None else layer["features"][selected_rows]
            )
            regret_targets.append(targets if selected_rows is None else targets[selected_rows])
            regret_masks.append(legal_mask if selected_rows is None else legal_mask[selected_rows])
            # Deeper infosets exist in the sampled traversal only when every
            # preceding traverser action was selected. Inverse path reach
            # restores their contribution to the full-expansion regression
            # objective.
            path_weights = layer["path_probability"].clamp_min(1e-12).reciprocal()
            if self.trainer.regret_record_weighting == "unit":
                path_weights = torch.ones_like(path_weights)
            elif self.trainer.regret_record_weighting == "sqrt":
                path_weights = path_weights.sqrt()
            regret_weights.append(path_weights if selected_rows is None else path_weights[selected_rows])
            next_values = node_values
            if profile:
                row = profile_by_depth[int(layer["depth"])]
                if use_cuda_events:
                    backup_end.record()
                    row["backup_events"] = (backup_start, backup_end)
                else:
                    row["backup_s"] = time.perf_counter() - cpu_backup_start

        regret_count = 0
        regret_weight_sum = 0.0
        regret_weight_square_sum = 0.0
        max_regret_weight = 0.0
        if regret_features:
            features = torch.cat(regret_features, dim=0)
            targets = torch.cat(regret_targets, dim=0)
            masks = torch.cat(regret_masks, dim=0)
            weights = torch.cat(regret_weights, dim=0)
            regret_count = int(features.shape[0])
            regret_weight_sum = float(weights.sum().item())
            regret_weight_square_sum = float(weights.square().sum().item())
            max_regret_weight = float(weights.max().item())
            if commit_records:
                self.trainer._add_device_records(
                    self.trainer.regret_buffers[traverser],
                    self.trainer.regret_validation_buffers[traverser],
                    features,
                    targets,
                    masks,
                    weights,
                )

        strategy_count = 0
        if strategy_features:
            features = torch.cat(strategy_features, dim=0)
            targets = torch.cat(strategy_targets, dim=0)
            masks = torch.cat(strategy_masks, dim=0)
            path_weights = torch.cat(
                strategy_path_probabilities,
                dim=0,
            ).clamp_min(1e-12).reciprocal()
            strategy_count = int(features.shape[0])
            actor_pid = 1 - traverser
            iteration_weight = self.trainer._strategy_record_weight()
            if hybrid is not None:
                iteration_weight /= hybrid.roots[traverser]
            if commit_records:
                self.trainer._add_device_records(
                    self.trainer.strategy_buffers[actor_pid],
                    self.trainer.strategy_validation_buffers[actor_pid],
                    features,
                    targets,
                    masks,
                    path_weights * iteration_weight,
                )

        result: Dict[str, object] = {
            "regret_records": regret_count,
            "strategy_records": strategy_count,
            "full_claim_edges": int(full_claim_edges.item()),
            "sampled_claim_edges": int(sampled_claim_edges.item()),
            "opponent_full_edges": int(opponent_full_edges.item()),
            "opponent_expanded_edges": int(opponent_expanded_edges.item()),
            "peak_frontier_rows": peak_frontier_rows,
            "total_frontier_rows": total_frontier_rows,
            "regret_weight_sum": regret_weight_sum,
            "regret_weight_square_sum": regret_weight_square_sum,
            "regret_weight_count": regret_count,
            "max_regret_weight": max_regret_weight,
        }
        if profile:
            if use_cuda_events:
                torch.cuda.synchronize(self.device)
            for row in depth_profile:
                full_edges = row.pop(
                    "traverser_claim_edges_full_tensor",
                    None,
                )
                if full_edges is not None:
                    row["traverser_claim_edges_full"] = int(
                        full_edges.item()
                    )
                events = row.pop("forward_events", None)
                if events is not None:
                    row["forward_s"] = events[0].elapsed_time(events[1]) / 1000.0
                backup_events = row.pop("backup_events", None)
                if backup_events is not None:
                    row["backup_s"] = (
                        backup_events[0].elapsed_time(backup_events[1]) / 1000.0
                    )
            result["depth_profile"] = depth_profile
            result["peak_rows"] = max(
                (
                    max(
                        int(row["active_rows_in"]),
                        int(row["active_rows_out"]),
                    )
                    for row in depth_profile
                ),
                default=0,
            )
            result["peak_allocated_bytes"] = (
                int(torch.cuda.max_memory_allocated(self.device))
                if self.device.type == "cuda"
                else 0
            )
            result["peak_reserved_bytes"] = (
                int(torch.cuda.max_memory_reserved(self.device))
                if self.device.type == "cuda"
                else 0
            )
            if next_values is not None:
                result["root_values"] = next_values.detach().cpu()
        return result
