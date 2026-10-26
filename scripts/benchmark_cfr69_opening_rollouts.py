"""Benchmark scalar and batched complete-game opening-leaf rollouts.

The batched path banks CALL probability at every decision, as the existing
opening-value collector does. It evaluates one policy network per turn over all
active leaves, so Python loops over game depth rather than over individual games.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor
from liars_poker.infoset import CALL
from liars_poker.serialization import load_policy


def deal_distribution(spec, hands):
    weights = np.asarray([
        [adjustment_factor(spec, (), first) * adjustment_factor(spec, first, second)
         for second in hands] for first in hands], dtype=np.float64)
    pairs = np.argwhere(weights > 0)
    probability = weights[pairs[:, 0], pairs[:, 1]]
    return pairs, probability / probability.sum()


def scalar_rollout(base, other, h0, h1, opening, uniforms, responder=None):
    history = 1 << opening
    mass = 1.0
    result = 0.0
    for depth in range(base.k):
        actor = history.bit_count() & 1
        claim = history.bit_length() - 1
        truth = bool(base.truth[claim][h0, h1])
        if actor and responder is not None:
            choice = responder._choice(history, h1, 1)
            if choice == CALL:
                result += mass * (1.0 if truth else -1.0)
                break
            history |= 1 << choice
            continue
        source = other if actor else base
        row = source._probs(history)[h1 if actor else h0]
        call = 1.0 if claim == base.k - 1 else float(row[0])
        result += mass * call * ((1.0 if truth else -1.0) if actor else
                                 (-1.0 if truth else 1.0))
        mass *= 1.0 - call
        if mass < 1e-12 or claim == base.k - 1:
            break
        claims = np.arange(claim + 1, base.k, dtype=np.int64)
        weights = np.asarray(row[claims + 1], dtype=np.float64)
        total = float(weights.sum())
        if total <= 0:
            raise ValueError("No continuing action mass")
        choice = min(int(np.searchsorted(np.cumsum(weights),
                                        uniforms[depth] * total, side="right")),
                     len(claims) - 1)
        history |= 1 << int(claims[choice])
    return result


class BatchedOpeningRollout:
    def __init__(self, path: str, device: str, opponent: str | None = None,
                 depth1_responder: bool = False, batch_responder: bool = False,
                 responder_history_batch_size: int = 32,
                 responder_opening_policy: np.ndarray | None = None):
        torch.set_num_threads(1)
        if depth1_responder and opponent is not None:
            raise ValueError("Depth-one responder and fixed opponent are exclusive")
        policy, spec = load_policy(path)
        policy.device = torch.device(device)
        for model in (policy.model_p1, policy.model_p2):
            model.to(policy.device)
        policy.eval()
        if opponent is not None:
            other, other_spec = load_policy(opponent)
            if other_spec != spec:
                raise ValueError("Opponent game spec differs from blueprint")
            other.device = policy.device
            other.model_p2.to(other.device)
            other.eval()
        else:
            other = policy
        self.device = policy.device
        self.model = (policy.model_p1, other.model_p2)
        self.n_claims = len(policy.rules.claims)
        self.rank_count = spec.ranks
        base = BatchedLimitedBestResponse(
            policy, depth=1, root_probabilities=responder_opening_policy)
        self.hands = tuple(base.hands)
        self.hand_features = torch.as_tensor(
            policy.encoder.encode_hands(self.hands, ())[:, :spec.ranks],
            device=self.device,
        )
        self.truth = torch.as_tensor(np.stack(base.truth), device=self.device)
        self.claim_indices = torch.arange(self.n_claims, device=self.device)
        self.responder = base if depth1_responder else None
        self.batch_responder = batch_responder
        self.responder_history_batch_size = responder_history_batch_size
        self.root_choices = np.full((self.n_claims, len(self.hands)), -2,
                                    dtype=np.int16)
        self.later_choices: dict[tuple[int, int], int] = {}
        self.vectorized_responder_keys = False
        self.profile_later_hand_groups = False
        self.later_hand_groups: dict[int, list[int]] = {}
        self.p2_shared_queries = 0
        self.p2_shared_rows = 0
        self.p2_shared_unique_histories = 0
        self.p2_shared_seconds = 0.0
        self.root_choice_s = 0.0
        self.later_choice_s = 0.0
        self.later_pack_s = 0.0
        self.later_group_s = 0.0
        self.later_responder_s = 0.0
        self.later_scatter_s = 0.0
        self.later_visits = 0
        self.later_unique = 0
        self.p1_third_overlay = None
        self.p1_first_overlay = None
        self.precomputed_first_responder_depth = None
        self.precomputed_first_responder_choices = None

    def prepare_first_responder_choices(self, root: tuple[int, ...]) -> float:
        """Cache the frozen P2 reply at every leaf claim and P2 hand on GPU.

        A continuation query from this root always reaches its first P2 turn
        immediately after one legal P1 raise. The choices depend on that public
        history and P2's hand, never on P1's hand or rollout draws.
        """
        if self.responder is None or len(root) % 2 or root[-1] >= self.n_claims - 1:
            raise ValueError("Expected a nonterminal P1 decision root and responder")
        started = time.perf_counter()
        claims = np.arange(root[-1] + 1, self.n_claims, dtype=np.int64)
        base = sum(1 << claim for claim in root)
        table = np.full((self.n_claims, len(self.hands)), -2, dtype=np.int16)
        hands = np.arange(len(self.hands), dtype=np.int64)
        for claim in claims:
            history = base | (1 << int(claim))
            table[claim] = self.responder.depth_one_choices_many(
                [history] * len(hands), hands, 1,
                history_batch_size=self.responder_history_batch_size)
        self.precomputed_first_responder_choices = torch.as_tensor(
            table.astype(np.int64), device=self.device)
        self.precomputed_first_responder_depth = len(root) + 1
        return time.perf_counter() - started

    def clear_first_responder_choices(self) -> None:
        self.precomputed_first_responder_choices = None
        self.precomputed_first_responder_depth = None

    def shared_p2_probabilities(self, history: torch.Tensor,
                                hand: torch.Tensor) -> torch.Tensor | None:
        """Reuse the responder's B rows for repeated P2 rollout histories.

        Return None when fetching every unique history for all hands would
        require at least as many network rows as direct trajectory inference.
        """
        if self.responder is None:
            return None
        started = time.perf_counter()
        packed = np.packbits(history.to(dtype=torch.uint8).cpu().numpy(),
                             axis=1, bitorder="little")
        row_keys = np.ascontiguousarray(packed).view(
            np.dtype((np.void, packed.shape[1]))).ravel()
        unique, inverse = np.unique(row_keys, return_inverse=True)
        if len(unique) * len(self.hands) >= len(hand):
            return None
        hids = [int.from_bytes(bytes(key), "little") for key in unique]
        order = np.argsort(inverse, kind="stable")
        offsets = np.concatenate(([0], np.cumsum(
            np.bincount(inverse, minlength=len(unique)))))
        hand_cpu = hand.cpu().numpy()
        selected = np.empty((len(hand_cpu), self.n_claims + 1), dtype=np.float32)
        for lo in range(0, len(hids), 256):
            hi = min(lo + 256, len(hids))
            self.responder._fetch(hids[lo:hi])
            for i in range(lo, hi):
                rows = order[offsets[i]:offsets[i + 1]]
                selected[rows] = self.responder._probs(hids[i])[hand_cpu[rows]]
        self.p2_shared_queries += 1
        self.p2_shared_rows += len(hand_cpu)
        self.p2_shared_unique_histories += len(hids)
        self.p2_shared_seconds += time.perf_counter() - started
        return torch.as_tensor(selected, device=self.device)

    def _response_actions(self, history: torch.Tensor, last: torch.Tensor,
                          hand: torch.Tensor, depth: int, seat: int = 1) -> torch.Tensor:
        if depth == self.precomputed_first_responder_depth:
            return self.precomputed_first_responder_choices[last, hand]
        hand_cpu = hand.cpu().numpy()
        if depth == 0:
            last_cpu = last.cpu().numpy()
            for claim in np.unique(last_cpu):
                if self.root_choices[claim, 0] != -2:
                    continue
                started = time.perf_counter()
                if self.batch_responder:
                    self.root_choices[claim] = self.responder.depth_one_choices_many(
                        [1 << int(claim)] * len(self.hands),
                        np.arange(len(self.hands)), seat,
                        history_batch_size=self.responder_history_batch_size)
                else:
                    self.root_choices[claim] = [
                        self.responder._choice(1 << int(claim), h, seat)
                        for h in range(len(self.hands))]
                self.root_choice_s += time.perf_counter() - started
            actions = self.root_choices[last_cpu, hand_cpu]
        else:
            pack_started = time.perf_counter()
            packed = np.packbits(history.to(dtype=torch.uint8).cpu().numpy(),
                                 axis=1, bitorder="little")
            self.later_pack_s += time.perf_counter() - pack_started
            if self.vectorized_responder_keys:
                if packed.shape[1] != 9 or len(self.hands) > 256:
                    raise ValueError("Vectorized responder keys require 69 claims and <=256 hands")
                started = time.perf_counter()
                keys = np.empty(len(hand_cpu), dtype=[
                    ("low", "<u8"), ("high", "u1"), ("hand", "u1")])
                keys["low"] = np.ascontiguousarray(packed[:, :8]).view("<u8").ravel()
                keys["high"] = packed[:, 8]
                keys["hand"] = hand_cpu
                unique, inverse = np.unique(keys, return_inverse=True)
                histories = [int(low) | (int(high) << 64)
                             for low, high in zip(unique["low"], unique["high"])]
                self.later_group_s += time.perf_counter() - started
                responder_started = time.perf_counter()
                selected = self.responder.depth_one_choices_many(
                    histories, unique["hand"].astype(np.int64), seat,
                    history_batch_size=self.responder_history_batch_size)
                self.later_responder_s += time.perf_counter() - responder_started
                scatter_started = time.perf_counter()
                actions = selected[inverse]
                self.later_scatter_s += time.perf_counter() - scatter_started
                self.later_choice_s += time.perf_counter() - started
                self.later_visits += len(actions)
                self.later_unique += len(unique)
                return torch.as_tensor(actions.astype(np.int64), device=self.device)
            actions = np.empty(len(hand_cpu), dtype=np.int16)
            started = time.perf_counter()
            missing = {}
            for i, (bits, h) in enumerate(zip(packed, hand_cpu)):
                history_id = int.from_bytes(bits.tobytes(), "little")
                key = (history_id, int(h))
                choice = self.later_choices.get(key)
                if choice is None:
                    if self.batch_responder:
                        missing.setdefault(key, []).append(i)
                    else:
                        choice = self.responder._choice(history_id, int(h), seat)
                        self.later_choices[key] = choice
                        self.later_unique += 1
                        actions[i] = choice
                else:
                    actions[i] = choice
            self.later_group_s += time.perf_counter() - started
            if missing:
                new_keys = list(missing)
                if self.profile_later_hand_groups:
                    counts: dict[int, int] = {}
                    for hid, _ in new_keys:
                        counts[hid] = counts.get(hid, 0) + 1
                    self.later_hand_groups.setdefault(depth, []).extend(counts.values())
                responder_started = time.perf_counter()
                choices = self.responder.depth_one_choices_many(
                    [key[0] for key in new_keys],
                    [key[1] for key in new_keys], seat,
                    history_batch_size=self.responder_history_batch_size)
                self.later_responder_s += time.perf_counter() - responder_started
                scatter_started = time.perf_counter()
                for key, choice in zip(new_keys, choices):
                    self.later_choices[key] = int(choice)
                    for index in missing[key]:
                        actions[index] = choice
                self.later_scatter_s += time.perf_counter() - scatter_started
                self.later_unique += len(new_keys)
            self.later_choice_s += time.perf_counter() - started
            self.later_visits += len(actions)
        return torch.as_tensor(actions.astype(np.int64), device=self.device)

    @torch.inference_mode()
    def run(self, h0: np.ndarray, h1: np.ndarray, opening: np.ndarray,
            uniforms: np.ndarray,
            p1_response_rows: dict[int, np.ndarray] | None = None,
            p1_first_overlay=None,
            p1_third_overlay=None,
            p1_late_resolver=None,
            third_root_mass: dict[tuple[int, ...], float] | None = None,
            terminal_decisions: np.ndarray | None = None,
            responder_seat: int = 1,
            p2_first_table: torch.Tensor | None = None) -> np.ndarray:
        device = self.device
        third = p1_third_overlay if p1_third_overlay is not None else self.p1_third_overlay
        first = p1_first_overlay if p1_first_overlay is not None else self.p1_first_overlay
        if third_root_mass is not None and third is None:
            raise ValueError("Third-root discovery requires a sparse overlay")
        h0_t = torch.as_tensor(h0.astype(np.int64), device=device)
        h1_t = torch.as_tensor(h1.astype(np.int64), device=device)
        last = torch.as_tensor(opening.astype(np.int64), device=device)
        draw = torch.as_tensor(uniforms, dtype=torch.float32, device=device)
        active_ids = torch.arange(len(h0), device=device)
        history = torch.zeros((len(h0), self.n_claims), dtype=torch.float32,
                              device=device)
        history.scatter_(1, last[:, None], 1.0)
        mass = torch.ones(len(h0), device=device)
        result = torch.zeros(len(h0), device=device)
        terminal = None
        if terminal_decisions is not None:
            expected_shape = (len(h0), 1 + (self.n_claims + 1) // 2)
            if terminal_decisions.shape != expected_shape:
                raise ValueError(f"terminal_decisions must have shape {expected_shape}")
            terminal = torch.zeros(expected_shape, device=device)
        for depth in range(self.n_claims):
            if active_ids.numel() == 0:
                break
            actor = (depth + 1) & 1
            hand = h1_t if actor else h0_t
            if actor == responder_seat and self.responder is not None:
                choices = self._response_actions(history, last, hand, depth,
                                                 seat=responder_seat)
                call = (choices == CALL).float()
            else:
                if actor == 1 and depth == 0 and p2_first_table is not None:
                    probs = p2_first_table[last, h1_t]
                else:
                    features = torch.cat((self.hand_features[hand], history), dim=1)
                    logits = self.model[actor](features)
                    legal = self.claim_indices[None, :] > last[:, None]
                    logits[:, 1:].masked_fill_(~legal, -torch.inf)
                    probs = torch.softmax(logits, dim=1)
                # Optional full-policy overlay at P1's first response after
                # P2's opening raise. The public history selects the row; the
                # private P1 hand indexes it. All later P1 play remains B.
                if actor == 0 and depth == 1 and first is not None:
                    probs = first.apply(history, h0_t)
                elif actor == 0 and depth == 1 and p1_response_rows:
                    packed = np.packbits(history.to(dtype=torch.uint8).cpu().numpy(),
                                         axis=1, bitorder="little")
                    hids = [int.from_bytes(row.tobytes(), "little") for row in packed]
                    h0_cpu = h0_t.cpu().numpy()
                    groups = {}
                    for index, hid in enumerate(hids):
                        groups.setdefault(hid, []).append(index)
                    for hid, grouped_indices in groups.items():
                        row = p1_response_rows.get(hid)
                        if row is None:
                            continue
                        indices = np.asarray(grouped_indices, dtype=np.int64)
                        probs[indices] = torch.as_tensor(
                            row[h0_cpu[indices]], dtype=probs.dtype, device=device)
                if actor == 0 and depth == 3 and third is not None:
                    if third_root_mass is not None:
                        ranks, claims = third.rank_history(history)
                        unique, first, inverse = np.unique(
                            ranks.cpu().numpy(), return_index=True,
                            return_inverse=True)
                        weights = np.bincount(inverse,
                                              weights=mass.cpu().numpy(),
                                              minlength=len(unique))
                        roots = claims[torch.as_tensor(first, device=device)].cpu().numpy()
                        for root, weight in zip(roots, weights):
                            key = tuple(int(c) for c in root)
                            third_root_mass[key] = (third_root_mass.get(key, 0.0)
                                                    + float(weight))
                    probs = third.apply(history, h0_t, probs)
                if actor == 0 and depth >= 3 and p1_late_resolver is not None:
                    probs = p1_late_resolver.apply(history, h0_t, probs)
                call = probs[:, 0]
            claim_true = self.truth[last, h0_t, h1_t]
            # P1 wins if P2 calls a true claim, or P1 calls a false claim.
            sign = torch.where(claim_true, 1.0, -1.0)
            if actor == 0:
                sign = -sign
            if terminal is not None:
                terminal[active_ids, (depth + 3) // 2] += mass * call
            result[active_ids] += mass * call * sign
            mass = mass * (1.0 - call)
            keep = (mass >= 1e-12) & (last < self.n_claims - 1)
            if not bool(keep.any()):
                break
            if actor == responder_seat and self.responder is not None:
                next_claim = choices[keep]
            else:
                next_probs = probs[keep, 1:]
                thresholds = draw[active_ids[keep], depth] * next_probs.sum(dim=1)
                next_claim = (torch.cumsum(next_probs, dim=1)
                              <= thresholds[:, None]).sum(dim=1).clamp_max(self.n_claims - 1)
            active_ids = active_ids[keep]
            h0_t = h0_t[keep]
            h1_t = h1_t[keep]
            history = history[keep]
            history.scatter_(1, next_claim[:, None], 1.0)
            last = next_claim
            mass = mass[keep]
        if terminal is not None:
            terminal_decisions[:] = terminal.cpu().numpy()
        return result.cpu().numpy()


def sample_inputs(path: str, count: int, seed: int, max_opening: int):
    policy, spec = load_policy(path)
    base = BatchedLimitedBestResponse(policy, depth=1)
    pairs, weights = deal_distribution(spec, base.hands)
    rng = np.random.default_rng(seed)
    samples = pairs[rng.choice(len(pairs), size=count, p=weights)]
    opening = rng.integers(0, max_opening + 1, size=count, dtype=np.uint8)
    uniforms = rng.random((count, base.k), dtype=np.float32)
    return samples[:, 0].astype(np.uint8), samples[:, 1].astype(np.uint8), opening, uniforms


def batch_worker(path: str, opponent: str | None, depth1_responder: bool,
                 device: str,
                 h0: np.ndarray, h1: np.ndarray,
                 opening: np.ndarray, uniforms: np.ndarray, batch_size: int):
    engine = BatchedOpeningRollout(path, device, opponent, depth1_responder)
    result = np.empty(len(h0), dtype=np.float32)
    start = time.perf_counter()
    for start_idx in range(0, len(h0), batch_size):
        stop = min(start_idx + batch_size, len(h0))
        result[start_idx:stop] = engine.run(
            h0[start_idx:stop], h1[start_idx:stop], opening[start_idx:stop],
            uniforms[start_idx:stop],
        )
    return result, time.perf_counter() - start, {
        "root_choice_s": engine.root_choice_s,
        "later_choice_s": engine.later_choice_s,
        "later_visits": engine.later_visits,
        "later_unique": engine.later_unique,
        "responder_network_rows": (engine.responder.network_rows
                                   if engine.responder is not None else 0),
    }


def run(args):
    if args.depth1_responder and args.opponent is not None:
        raise ValueError("Depth-one responder and fixed opponent are exclusive")
    h0, h1, opening, uniforms = sample_inputs(
        str(args.base), args.samples, args.seed, args.max_opening)
    if args.method == "scalar":
        policy, _ = load_policy(str(args.base))
        policy.device = torch.device(args.device)
        for model in (policy.model_p1, policy.model_p2):
            model.to(policy.device)
        base = BatchedLimitedBestResponse(policy, depth=1, cache_size=25000,
                                           max_batch_histories=128)
        if args.depth1_responder:
            responder = base
            other = base
        elif args.opponent is None:
            responder = None
            other = base
        else:
            responder = None
            opponent, other_spec = load_policy(str(args.opponent))
            if other_spec != policy.spec:
                raise ValueError("Opponent game spec differs from blueprint")
            opponent.device = torch.device(args.device)
            for model in (opponent.model_p1, opponent.model_p2):
                model.to(opponent.device)
            opponent.eval()
            other = BatchedLimitedBestResponse(opponent, depth=1,
                                                cache_size=25000,
                                                max_batch_histories=128)
        result = np.empty(args.samples, dtype=np.float32)
        start = time.perf_counter()
        for i in range(args.samples):
            result[i] = scalar_rollout(base, other, int(h0[i]), int(h1[i]),
                                       int(opening[i]), uniforms[i], responder)
        worker_time = time.perf_counter() - start
        counters = {}
    else:
        start = time.perf_counter()
        if args.workers == 1:
            result, worker_time, counters = batch_worker(
                str(args.base), str(args.opponent) if args.opponent else None,
                args.depth1_responder, args.device, h0, h1, opening, uniforms,
                args.batch_size)
        else:
            indices = np.array_split(np.arange(args.samples), args.workers)
            with ProcessPoolExecutor(max_workers=args.workers,
                                     mp_context=mp.get_context("spawn")) as pool:
                futures = [pool.submit(batch_worker, str(args.base),
                                       str(args.opponent) if args.opponent else None,
                                       args.depth1_responder, args.device,
                                       h0[idx], h1[idx], opening[idx],
                                       uniforms[idx], args.batch_size)
                           for idx in indices if len(idx)]
                chunks = [future.result() for future in futures]
            result = np.concatenate([chunk[0] for chunk in chunks])
            worker_time = max(chunk[1] for chunk in chunks)
            counters = {key: sum(chunk[2][key] for chunk in chunks)
                        for key in chunks[0][2]}
        elapsed = time.perf_counter() - start
    if args.method == "scalar":
        elapsed = worker_time
    summary = {"method": args.method, "samples": args.samples,
               "opponent": ("depth1" if args.depth1_responder else
                            str(args.opponent) if args.opponent else "blueprint"),
               "max_opening": args.max_opening, "batch_size": args.batch_size,
               "workers": args.workers, "device": args.device,
               "elapsed_s": elapsed, "worker_time_s": worker_time,
               "leaves_per_s": args.samples / elapsed,
               "mean_return": float(result.mean()),
               "checksum": float(result.astype(np.float64).sum()), **counters}
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        np.save(args.output / f"{args.method}_{args.workers}_values.npy", result)
        (args.output / f"{args.method}_{args.workers}_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--opponent", type=Path)
    parser.add_argument("--depth1-responder", action="store_true")
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=604090)
    parser.add_argument("--max-opening", type=int, default=68)
    parser.add_argument("--method", choices=("scalar", "batch"), default="batch")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path)
    run(parser.parse_args())
