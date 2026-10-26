"""Build a full P1 depth-one continuation column against a solved P2 first reply.

P2's saved first reply is used when the responder computes its hand posterior;
P2 follows B after that reply. P1 replans at every later P1 decision. The
three-claim value is from P1's perspective and uses exact CALL expectations.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import ctypes
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.serialization import load_policy
from liars_poker.infoset import CALL
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse, _ProbCache
from scripts.benchmark_cfr69_first_response_leaves import run_prefix
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout
from scripts.evaluate_cfr69_p2_fresh_p1_d1 import CustomBatchedBR
from scripts.run_cfr69_nested_table_first import write_json


class StableGroupOpeningRollout(BatchedOpeningRollout):
    """Group a single root's monotone continuation trajectories without Python rows."""

    def _response_actions(self, history: torch.Tensor, last: torch.Tensor,
                          hand: torch.Tensor, depth: int, seat: int = 1) -> torch.Tensor:
        if depth <= 0:
            return super()._response_actions(history, last, hand, depth, seat)
        pack_started = time.perf_counter()
        packed = np.packbits(history.to(dtype=torch.uint8).cpu().numpy(),
                             axis=1, bitorder="little")
        hands = np.ascontiguousarray(hand.cpu().numpy(), dtype=np.int64)
        self.later_pack_s += time.perf_counter() - pack_started
        started = time.perf_counter()
        if not hasattr(self, "group_native"):
            library = ctypes.CDLL(str(ROOT / "artifacts/cfr69_d1_score_pilot.so"))
            self.group_native = library.cfr69_stable_groups
            self.group_native.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                          ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
            self.group_native.restype = ctypes.c_int
        if packed.shape[1] != 9 or len(self.hands) > 256:
            raise ValueError("Native groups require 69 claims and <=256 hands")
        first = np.empty(len(hands), dtype=np.int32)
        inverse = np.empty(len(hands), dtype=np.int32)
        count = self.group_native(packed.ctypes.data, hands.ctypes.data, len(hands),
                                  first.ctypes.data, inverse.ctypes.data)
        first = first[:count]
        histories = [int.from_bytes(packed[i].tobytes(), "little") for i in first]
        self.later_group_s += time.perf_counter() - started
        responder_started = time.perf_counter()
        selected = self.responder.depth_one_choices_many(
            histories, hands[first], seat,
            history_batch_size=self.responder_history_batch_size)
        self.later_responder_s += time.perf_counter() - responder_started
        scatter_started = time.perf_counter()
        actions = selected[inverse]
        self.later_scatter_s += time.perf_counter() - scatter_started
        self.later_choice_s += time.perf_counter() - started
        self.later_visits += len(hands)
        self.later_unique += count
        return torch.as_tensor(actions.astype(np.int64), device=self.device)


class FirstReplyBPolicy:
    """Behavioral P2 policy with a tabular first reply and B thereafter."""
    def __init__(self, blueprint: Path, snapshot: Path,
                 prefetch_histories: int = 32, cache_size: int = 8000,
                 group_kernel: str = "python"):
        base, self.spec = load_policy(str(blueprint))
        self.encoder, self.device = base.encoder, torch.device("cuda")
        engine_type = StableGroupOpeningRollout if group_kernel == "native" else BatchedOpeningRollout
        self.engine = engine_type(str(blueprint), "cuda")
        self.k = self.engine.n_claims
        self.n = len(self.engine.hands)
        self.first = np.load(snapshot / "p2_first.npy", mmap_mode="r")
        if self.first.shape != (self.k, self.n, self.k + 1):
            raise ValueError("P2 first-reply snapshot has wrong shape")
        self.cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self.max_cache = cache_size
        self.prefetch_histories = prefetch_histories
        self.prefetch_seconds = 0.0
        self.prefetch_queries = 0
        self.prefetch_network_rows = 0

    def _model(self, parity: int):
        """Expose B's P2 network to the vectorized responder prefetch path."""
        if parity != 1:
            raise ValueError("A P1 responder should query only P2 histories")
        return self.engine.model[1]

    def prefetch(self, hids: list[int]) -> None:
        started = time.perf_counter()
        missing = [int(h) for h in dict.fromkeys(hids) if int(h) not in self.cache]
        for at in range(0, len(missing), self.prefetch_histories):
            chunk = missing[at:at + self.prefetch_histories]
            rows = np.empty((len(chunk), self.n, self.k + 1), np.float32)
            queried = []
            for i, hid in enumerate(chunk):
                if hid.bit_count() == 1:
                    rows[i] = self.first[hid.bit_length() - 1]
                else:
                    queried.append(i)
            if queried:
                histories = torch.zeros((len(queried), self.n, self.k), device="cuda")
                last = []
                for q, i in enumerate(queried):
                    claims = [claim for claim in range(self.k)
                              if (chunk[i] >> claim) & 1]
                    histories[q, :, claims] = 1
                    last.append(claims[-1])
                features = torch.cat((self.engine.hand_features[None].expand(
                    len(queried), -1, -1), histories), dim=2)
                with torch.inference_mode():
                    logits = self.engine.model[1](features.reshape(
                        len(queried) * self.n, -1)).reshape(
                            len(queried), self.n, self.k + 1)
                    legal = self.engine.claim_indices[None, :] > torch.as_tensor(
                        last, device="cuda")[:, None]
                    logits[:, :, 1:].masked_fill_(~legal[:, None, :], -torch.inf)
                    result = torch.softmax(logits, dim=2).cpu().numpy()
                self.prefetch_queries += 1
                self.prefetch_network_rows += len(queried) * self.n
                rows[queried] = result
            for i, hid in enumerate(chunk):
                self.cache[hid] = rows[i]
                self.cache.move_to_end(hid)
            while len(self.cache) > self.max_cache:
                self.cache.popitem(last=False)
        self.prefetch_seconds += time.perf_counter() - started

    def probabilities_for_hid(self, hid: int) -> np.ndarray:
        hid = int(hid)
        if hid not in self.cache:
            self.prefetch([hid])
        return self.cache[hid]


class VectorizedFirstReplyBR(BatchedLimitedBestResponse):
    """Use M-series sized network batches, substituting Q's saved first reply."""

    def _native_values(self, hid: int, hands: np.ndarray,
                       seat: int) -> tuple[list[int], np.ndarray]:
        # Native kernel has a CALL column and assumes a preceding claim.
        # At the opening there is neither: use the vectorized exact formula.
        if hid == 0:
            return self._matmul_values(hid, hands, seat, np.float64)
        library = getattr(self, "native_library", None)
        if library is None:
            path = ROOT / "artifacts/cfr69_d1_score_pilot.so"
            if not path.exists():
                raise FileNotFoundError(f"Compile the native score kernel first: {path}")
            library = ctypes.CDLL(str(path)).cfr69_d1_scores
            library.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
            library.restype = None
            self.native_library = library
            self.native_truth = np.ascontiguousarray(self._true, dtype=np.uint8)
        reach = np.ascontiguousarray(self._reach(hid, seat), dtype=np.float64)
        actions = self._actions(hid)
        claims = np.asarray([action for action in actions if action != CALL],
                            dtype=np.int32)
        rows = [self._probs(hid | (1 << int(claim))) for claim in claims]
        if any(row.dtype != np.float32 or not row.flags.c_contiguous for row in rows):
            return self._matmul_values(hid, hands, seat, np.float64)
        pointers = np.asarray([row.ctypes.data for row in rows], dtype=np.uint64)
        selected = np.ascontiguousarray(hands, dtype=np.int32)
        values = np.empty((len(hands), len(actions)), dtype=np.float64)
        library(pointers.ctypes.data, claims.ctypes.data, len(claims),
                selected.ctypes.data, len(selected), reach.ctypes.data,
                self.blockers.ctypes.data, self.native_truth.ctypes.data,
                self._last_claim(hid), self.n, self.k, values.ctypes.data)
        return actions, values

    def _matmul_values(self, hid: int, hands: np.ndarray,
                       seat: int, dtype: np.dtype) -> tuple[list[int], np.ndarray]:
        reach = self._reach(hid, seat)
        bw = (self.blockers[hands] * reach[None, :]).astype(dtype, copy=False)
        actions = self._actions(hid)
        values = np.full((len(hands), len(actions)), -1.0, dtype=dtype)
        if CALL in actions:
            last = self._last_claim(hid)
            values[:, actions.index(CALL)] = np.einsum(
                "hn,hn->h", bw,
                self._not_true[hands, :, last].astype(dtype, copy=False))
        claim_positions = [i for i, action in enumerate(actions) if action != CALL]
        if claim_positions:
            claims = np.asarray([actions[i] for i in claim_positions], dtype=np.int64)
            S = np.stack([self._probs(hid | (1 << int(action)))
                          for action in claims]).astype(dtype, copy=False)
            true = self._true[hands][:, :, claims].astype(dtype, copy=False)
            call_value = np.einsum("hn,mn,hnm->hm", bw, S[:, :, 0], true)
            left = (bw[:, :, None] * self._not_true[hands].astype(
                dtype, copy=False)).reshape(len(hands), -1)
            right = S[:, :, 1:].reshape(len(claims), -1)
            values[:, claim_positions] = call_value + left @ right.T
        return actions, values

    def _depth_one_choices_for_hands(self, hid: int, hands: np.ndarray,
                                     seat: int) -> np.ndarray:
        if getattr(self, "choice_kernel", "einsum") == "einsum":
            return super()._depth_one_choices_for_hands(hid, hands, seat)
        score_started = time.perf_counter()
        if self.epsilon != 0:
            raise ValueError("Matrix choice kernel requires epsilon=0")
        hybrid = self.choice_kernel == "hybrid"
        if self.choice_kernel == "native":
            actions, values = self._native_values(hid, hands, seat)
        else:
            actions, values = self._matmul_values(
                hid, hands, seat, np.float32 if hybrid else np.float64)
        result = np.asarray(actions, dtype=np.int16)[values.argmax(axis=1)]
        if self.choice_kernel == "native" and len(actions) > 1:
            top_two = np.partition(values, -2, axis=1)[:, -2:]
            uncertain = (top_two[:, 1] - top_two[:, 0]) <= 1e-10
            if uncertain.any():
                exact_actions, exact_values = self._matmul_values(
                    hid, hands[uncertain], seat, np.float64)
                result[uncertain] = np.asarray(exact_actions, dtype=np.int16)[
                    exact_values.argmax(axis=1)]
                self.native_fallback_hands = getattr(
                    self, "native_fallback_hands", 0) + int(uncertain.sum())
        if hybrid and len(actions) > 1:
            top_two = np.partition(values, -2, axis=1)[:, -2:]
            uncertain = (top_two[:, 1] - top_two[:, 0]) <= 1e-4
            if uncertain.any():
                subset = hands[uncertain]
                exact_actions, exact_values = self._matmul_values(
                    hid, subset, seat, np.float64)
                result[uncertain] = np.asarray(exact_actions, dtype=np.int16)[
                    exact_values.argmax(axis=1)]
                self.hybrid_fallback_hands = getattr(
                    self, "hybrid_fallback_hands", 0) + len(subset)
            self.hybrid_total_hands = getattr(
                self, "hybrid_total_hands", 0) + len(hands)
        self.choice_score_s = getattr(self, "choice_score_s", 0.0) + (
            time.perf_counter() - score_started)
        return result

    def _fetch(self, hids: list[int]) -> None:
        if getattr(self, "touch_cached", False):
            for hid in dict.fromkeys(hids):
                if hid in self._probs:
                    self._probs(hid)
        for hid in dict.fromkeys(hids):
            if hid.bit_count() == 1 and hid not in self._probs:
                self._probs.put(hid, self.opponent.first[hid.bit_length() - 1])
        super()._fetch(hids)


class OwnedProbCache(_ProbCache):
    """Store independent rows so one cache entry cannot retain a full batch."""

    def put(self, hid: int, row: np.ndarray) -> None:
        super().put(hid, np.array(row, copy=True))


class GPUFeatureFirstReplyBR(VectorizedFirstReplyBR):
    """Build history/hand features and legality masks on the GPU."""

    def _fetch(self, hids: list[int]) -> None:
        unique = list(dict.fromkeys(int(h) for h in hids))
        if getattr(self, "touch_cached", False):
            for hid in unique:
                if hid in self._probs:
                    self._probs(hid)
        for hid in unique:
            if hid.bit_count() == 1 and hid not in self._probs:
                self._probs.put(hid, self.opponent.first[hid.bit_length() - 1])
        todo = [hid for hid in unique if hid not in self._probs]
        if not todo:
            return
        started = time.perf_counter()
        policy = self.opponent
        engine = policy.engine
        width = (self.k + 7) // 8
        for parity in (0, 1):
            group = [hid for hid in todo if (hid.bit_count() & 1) == parity]
            for at in range(0, len(group), self.max_batch_histories):
                chunk = group[at:at + self.max_batch_histories]
                m = len(chunk)
                packed = np.frombuffer(
                    b"".join(hid.to_bytes(width, "little") for hid in chunk),
                    dtype=np.uint8).reshape(m, width)
                bits = np.unpackbits(packed, axis=1, bitorder="little")[:, :self.k]
                history = torch.as_tensor(bits, device=policy.device,
                                          dtype=engine.hand_features.dtype)
                features = torch.cat((
                    engine.hand_features[None].expand(m, -1, -1),
                    history[:, None, :].expand(-1, self.n, -1)), dim=2)
                last = torch.as_tensor([hid.bit_length() - 1 for hid in chunk],
                                       device=policy.device)
                legal = torch.cat(((last >= 0)[:, None],
                                   engine.claim_indices[None, :] > last[:, None]),
                                  dim=1)
                with torch.inference_mode():
                    logits = policy._model(parity)(features.reshape(
                        m * self.n, -1)).reshape(m, self.n, self.k + 1)
                    probs = torch.softmax(logits.masked_fill(
                        ~legal[:, None, :], -torch.inf), dim=2).float().cpu().numpy()
                for i, hid in enumerate(chunk):
                    self._probs.put(hid, probs[i])
                self.batch_calls += 1
                self.network_queries += 1
                self.network_rows += m * self.n
        self.network_query_s += time.perf_counter() - started


def current_rss_bytes(field: str = "VmRSS") -> int | None:
    path = Path("/proc/self/status")
    if not path.exists():
        return None
    for line in path.read_text().splitlines():
        if line.startswith(field + ":"):
            return int(line.split()[1]) * 1024
    return None


def worker(args: argparse.Namespace, pairs: np.ndarray,
           triples: np.ndarray) -> None:
    init_started = time.perf_counter()
    torch.set_num_threads(1)
    opponent = FirstReplyBPolicy(args.blueprint, args.snapshot,
                                 args.prefetch_histories, args.prob_cache_size,
                                 args.group_kernel)
    if args.fetch_mode in ("vectorized", "gpu_features"):
        responder_class = (GPUFeatureFirstReplyBR if args.fetch_mode == "gpu_features"
                           else VectorizedFirstReplyBR)
        responder = responder_class(
            opponent, depth=1, cache_size=args.prob_cache_size,
            max_batch_histories=args.max_batch_histories)
    else:
        responder = CustomBatchedBR(opponent, depth=1,
                                    cache_size=args.prob_cache_size)
    if args.choice_kernel != "einsum" and args.fetch_mode == "original":
        raise ValueError("Matrix choice kernel requires vectorized or GPU feature fetch")
    responder.choice_kernel = args.choice_kernel
    if args.group_kernel == "native":
        # Legal actions depend only on the highest claim, not the full history.
        # Avoid retaining 100,000 duplicate tuples across roots in long workers.
        legal_by_length = [responder.rules.legal_actions_from_last(None)] + [
            responder.rules.legal_actions_from_last(claim) for claim in range(responder.k)]
        responder._actions = lambda hid: legal_by_length[hid.bit_length()]
    if args.cache_mode in ("owned", "safe"):
        responder._probs = OwnedProbCache(responder._probs.compute,
                                         responder._probs.maxsize)
    if args.cache_mode in ("touch", "safe"):
        responder.touch_cached = True
    engine = opponent.engine
    engine.responder = responder
    engine.batch_responder = True
    engine.responder_history_batch_size = args.responder_history_batch
    engine.vectorized_responder_keys = args.vectorized_responder_keys
    engine.profile_later_hand_groups = args.profile_later_hand_groups
    values = np.load(args.output / "values.npy", mmap_mode="r+")
    path = args.output / f"worker_{args.worker_id}.json"
    positions = range(args.worker_id, len(triples), args.workers)
    old = json.loads(path.read_text()) if path.exists() else {}
    done = int(old.get("completed_items", 0))
    h0 = np.repeat(pairs[:, 0], args.reps).astype(np.uint8)
    h1 = np.repeat(pairs[:, 1], args.reps).astype(np.uint8)
    started = time.perf_counter()
    init_seconds = started - init_started
    phases = {key: 0.0 for key in (
        "draw", "rollout", "reduce_write", "clear_caches", "flush_values",
        "empty_cuda_cache", "progress")}
    draw_cpu_seconds = 0.0
    draw_seed_seconds = 0.0
    uniform_buffer = (np.empty((len(h0), engine.n_claims), dtype=np.float32)
                      if args.draw_buffer == "reuse" else None)
    first_choice_seconds = 0.0
    rollout_seconds = 0.0
    new_items = 0
    root_records = []
    for item, at in enumerate(positions):
        if item < done:
            continue
        root_started = time.perf_counter()
        previous_phases = phases.copy()
        public_index = int(args.indices[at]) if args.indices is not None else at
        c, r, a = map(int, triples[at])
        first_choice_table = None
        if args.precompute_first:
            then = time.perf_counter()
            base_hid = (1 << c) | (1 << r) | (1 << a)
            table = np.full((engine.n_claims, opponent.n), -2, dtype=np.int16)
            hands = np.arange(opponent.n, dtype=np.int64)
            for claim in range(a + 1, engine.n_claims):
                hid = base_hid | (1 << claim)
                table[claim] = responder.depth_one_choices_many(
                    [hid] * opponent.n, hands, 0,
                    history_batch_size=args.responder_history_batch)
            first_choice_table = torch.as_tensor(table.astype(np.int64), device='cuda')
            first_choice_seconds += time.perf_counter() - then
        phase_started = time.perf_counter()
        cpu_started = time.process_time()
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, public_index]))
        draw_seed_seconds += time.perf_counter() - phase_started
        uniforms = rng.random((len(h0), engine.n_claims), dtype=np.float32,
                              out=uniform_buffer)
        draw_cpu_seconds += time.process_time() - cpu_started
        phases["draw"] += time.perf_counter() - phase_started
        then = time.perf_counter()
        first_p2_rows = None
        if args.dedup_first_p2:
            root_hid = (1 << c) | (1 << r) | (1 << a)
            responder._fetch([root_hid])
            first_p2_rows = torch.as_tensor(
                np.array(responder._probs(root_hid), copy=True), device="cuda")
        payoff = run_prefix(engine, h0, h1, c, r,
                            np.full(len(h0), a, dtype=np.uint8), uniforms,
                            responder_seat=0,
                            first_choices_by_claim=first_choice_table,
                            first_p2_rows=first_p2_rows,
                            reuse_p2_rows=args.reuse_p2_rows,
                            p2_forward_batch=args.p2_forward_batch)
        duration = time.perf_counter() - then
        rollout_seconds += duration
        phases["rollout"] += duration
        phase_started = time.perf_counter()
        if not np.all(np.isfinite(payoff)) or np.max(np.abs(payoff)) > 1.00001:
            raise AssertionError("Invalid P1 responder continuation payoff")
        values[at] = payoff.reshape(len(pairs), args.reps).mean(axis=1)
        phases["reduce_write"] += time.perf_counter() - phase_started
        new_items += 1
        phase_started = time.perf_counter()
        if len(engine.later_choices) > 50000:
            engine.later_choices.clear()
        if args.cache_mode in ("reset", "safe"):
            responder._probs.rows.clear()
            responder._reach.cache_clear()
            opponent.cache.clear()
            engine.later_choices.clear()
        phases["clear_caches"] += time.perf_counter() - phase_started
        if args.root_timings:
            root_records.append({"public_index": public_index, "claims": [c, r, a],
                                 "seconds_before_checkpoint": time.perf_counter() - root_started,
                                 "phase_seconds": {key: phases[key] - previous_phases[key]
                                                   for key in phases}})
        recycle = (args.max_new_items_per_worker > 0 and
                   new_items >= args.max_new_items_per_worker)
        if ((item + 1) % args.checkpoint_every == 0 or
                item + 1 == len(positions) or recycle):
            phase_started = time.perf_counter()
            values.flush()
            phases["flush_values"] += time.perf_counter() - phase_started
            phase_started = time.perf_counter()
            if args.cuda_cache_policy == "checkpoint":
                torch.cuda.empty_cache()
            phases["empty_cuda_cache"] += time.perf_counter() - phase_started
            phase_started = time.perf_counter()
            if root_records:
                root_records[-1]["rss_bytes"] = current_rss_bytes()
                root_records[-1]["cuda_reserved_bytes"] = torch.cuda.memory_reserved()
                with (args.output / f"roots_{args.worker_id}.jsonl").open("a") as root_log:
                    for record in root_records:
                        root_log.write(json.dumps(record) + "\n")
                root_records.clear()
            write_json(path, {"completed_items": item + 1,
                              "total_items": len(positions),
                              "last_public_index": public_index,
                              "last_root_seconds": time.perf_counter() - root_started,
                              "elapsed_seconds_session": time.perf_counter() - started,
                              "new_items_session": new_items,
                              "execution_options": {
                                  "fetch_mode": args.fetch_mode,
                                  "choice_kernel": args.choice_kernel,
                                  "group_kernel": args.group_kernel,
                                  "draw_buffer": args.draw_buffer,
                                  "cuda_cache_policy": args.cuda_cache_policy,
                                  "max_new_items_per_worker": args.max_new_items_per_worker,
                                  "numpy_madvise_hugepage": os.environ.get(
                                      "NUMPY_MADVISE_HUGEPAGE", "default")},
                              "initialization_seconds": init_seconds,
                              "draw_cpu_seconds": draw_cpu_seconds,
                              "draw_seed_seconds": draw_seed_seconds,
                              "phase_seconds": phases.copy(),
                              "last_root_phase_seconds": {
                                  key: phases[key] - previous_phases[key] for key in phases},
                              "cuda_allocated_bytes": torch.cuda.memory_allocated(),
                              "cuda_reserved_bytes": torch.cuda.memory_reserved(),
                              "responder_network_rows": responder.network_rows,
                              "responder_network_seconds": responder.network_query_s,
                              "responder_prob_cache_hits": responder._probs.hits,
                              "responder_prob_cache_misses": responder._probs.misses,
                              "responder_choice_score_seconds": getattr(
                                  responder, "choice_score_s", 0.0),
                              "hybrid_fallback_hands": getattr(
                                  responder, "hybrid_fallback_hands", 0),
                              "hybrid_total_hands": getattr(
                                  responder, "hybrid_total_hands", 0),
                              "native_fallback_hands": getattr(
                                  responder, "native_fallback_hands", 0),
                              "total_policy_network_rows": (responder.network_rows +
                                                            opponent.prefetch_network_rows),
                              "fetch_mode": args.fetch_mode,
                              "opponent_prefetch_seconds": opponent.prefetch_seconds,
                              "opponent_prefetch_queries": opponent.prefetch_queries,
                              "opponent_network_rows": opponent.prefetch_network_rows,
                              "opponent_cached_histories": len(opponent.cache),
                              "responder_cached_histories": responder._probs.cache_info().currsize,
                              "first_choice_seconds": first_choice_seconds,
                              "rollout_seconds": rollout_seconds,
                              "later_choice_seconds": engine.later_choice_s,
                              "later_pack_seconds": engine.later_pack_s,
                              "later_group_seconds": engine.later_group_s,
                              "later_responder_seconds": engine.later_responder_s,
                              "later_scatter_seconds": engine.later_scatter_s,
                              "later_choice_visits": engine.later_visits,
                              "later_choice_unique": engine.later_unique,
                              "p2_shared_queries": engine.p2_shared_queries,
                              "p2_shared_rows": engine.p2_shared_rows,
                              "p2_shared_unique_histories": engine.p2_shared_unique_histories,
                              "p2_shared_seconds": engine.p2_shared_seconds,
                              "later_hand_groups": {
                                  str(depth): {"public_histories": len(counts),
                                               "hand_decisions": int(sum(counts)),
                                               "median_hands": float(np.median(counts)),
                                               "p90_hands": float(np.quantile(counts, 0.9)),
                                               "max_hands": int(max(counts))}
                                  for depth, counts in engine.later_hand_groups.items()},
                              "rss_bytes": current_rss_bytes(),
                              "peak_rss_bytes": current_rss_bytes("VmHWM"),
                              "status": "complete" if item + 1 == len(positions)
                              else "running"})
            print(json.dumps({"worker": args.worker_id, "completed": item + 1,
                              "total": len(positions), "public_index": public_index,
                              "root_seconds": time.perf_counter() - root_started}),
                  flush=True)
            phases["progress"] += time.perf_counter() - phase_started
            if args.root_timings and (recycle or item + 1 == len(positions)):
                write_json(args.output / f"session_{args.worker_id}_{done}_{item + 1}.json",
                           json.loads(path.read_text()))
        if recycle:
            return


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--base-table", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--worker-id", type=int)
    ap.add_argument("--checkpoint-every", type=int, default=5)
    ap.add_argument("--cuda-cache-policy", choices=("checkpoint", "retain"),
                    default="checkpoint")
    ap.add_argument("--draw-buffer", choices=("allocate", "reuse"), default="allocate")
    ap.add_argument("--group-kernel", choices=("python", "native"), default="python")
    ap.add_argument("--root-timings", action="store_true")
    ap.add_argument("--prefetch-histories", type=int, default=32)
    ap.add_argument("--fetch-mode", choices=("original", "vectorized", "gpu_features"),
                    default="vectorized")
    ap.add_argument("--cache-mode", choices=("baseline", "touch", "owned",
                                            "reset", "safe"),
                    default="baseline")
    ap.add_argument("--dedup-first-p2", action="store_true")
    ap.add_argument("--reuse-p2-rows", action="store_true")
    ap.add_argument("--p2-forward-batch", type=int, default=0,
                    help="Cap direct P2 rollout network rows per forward (0 is uncapped)")
    ap.add_argument("--vectorized-responder-keys", action="store_true")
    ap.add_argument("--profile-later-hand-groups", action="store_true")
    ap.add_argument("--choice-kernel", choices=("einsum", "matmul", "hybrid", "native"),
                    default="einsum")
    ap.add_argument("--max-batch-histories", type=int, default=512)
    ap.add_argument("--responder-history-batch", type=int, default=32,
                    help="Distinct responder infosets grouped per choice call")
    ap.add_argument("--precompute-first", action="store_true")
    ap.add_argument("--prob-cache-size", type=int, default=8000)
    ap.add_argument("--max-new-items-per-worker", type=int, default=40,
                    help="Recycle each worker after this many new roots; 0 disables")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--indices", type=int, nargs="+",
                    help="Public-history indices for an isolated timing pilot")
    ap.add_argument("--seed", type=int, default=20261024)
    args = ap.parse_args()
    if (args.workers < 1 or args.reps < 1 or args.checkpoint_every < 1 or
            args.prefetch_histories < 1 or args.prob_cache_size < 1 or
            args.max_batch_histories < 1 or args.responder_history_batch < 1 or
            args.max_new_items_per_worker < 0):
        ap.error("workers, reps and checkpoint interval must be positive")
    if args.p2_forward_batch < 0:
        ap.error("p2-forward-batch must be nonnegative")
    if args.worker_id is not None and not 0 <= args.worker_id < args.workers:
        ap.error("invalid worker id")
    pairs = np.load(args.base_table / "hand_pairs.npy")
    source_public = np.load(args.base_table / "public_indices.npy")
    triples = np.asarray(list(combinations(range(69), 3)), dtype=np.uint8)
    if not np.array_equal(source_public, np.arange(len(triples))):
        raise ValueError("B/B source is not a complete ordered three-claim table")
    if args.indices is not None:
        if args.limit or min(args.indices) < 0 or max(args.indices) >= len(triples):
            ap.error("Invalid --indices or incompatible --limit")
        triples = triples[np.asarray(args.indices)]
    elif args.limit:
        triples = triples[:args.limit]
    config = {"blueprint": str(args.blueprint), "snapshot": str(args.snapshot),
              "base_table": str(args.base_table), "reps": args.reps,
              "workers": args.workers, "histories": len(triples),
              "hand_pairs": len(pairs), "seed": args.seed,
              "selected_public_indices": args.indices}
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError("Existing P1 responder column configuration differs")
    else:
        write_json(config_path, config)
        mm = np.lib.format.open_memmap(args.output / "values.npy", mode="w+",
                                       dtype="float16",
                                       shape=(len(triples), len(pairs)))
        mm.flush()
    if args.worker_id is not None:
        worker(args, pairs, triples)
        return
    processes = []
    logs = []
    commands = []
    restarts = [0] * args.workers
    started = time.perf_counter()
    try:
        for wid in range(args.workers):
            command = [sys.executable, "-u", __file__,
                       "--blueprint", str(args.blueprint), "--snapshot", str(args.snapshot),
                       "--base-table", str(args.base_table), "--output", str(args.output),
                       "--reps", str(args.reps), "--workers", str(args.workers),
                       "--worker-id", str(wid), "--checkpoint-every",
                       str(args.checkpoint_every), "--limit", str(args.limit),
                       "--cuda-cache-policy", args.cuda_cache_policy,
                       "--draw-buffer", args.draw_buffer,
                       "--group-kernel", args.group_kernel,
                       "--prefetch-histories", str(args.prefetch_histories),
                       "--fetch-mode", args.fetch_mode,
                       "--cache-mode", args.cache_mode,
                       "--choice-kernel", args.choice_kernel,
                       "--max-batch-histories", str(args.max_batch_histories),
                       "--responder-history-batch", str(args.responder_history_batch),
                       "--prob-cache-size", str(args.prob_cache_size),
                       "--max-new-items-per-worker", str(args.max_new_items_per_worker),
                       "--p2-forward-batch", str(args.p2_forward_batch),
                       "--seed", str(args.seed)]
            if args.precompute_first:
                command.append("--precompute-first")
            if args.root_timings:
                command.append("--root-timings")
            if args.dedup_first_p2:
                command.append("--dedup-first-p2")
            if args.reuse_p2_rows:
                command.append("--reuse-p2-rows")
            if args.vectorized_responder_keys:
                command.append("--vectorized-responder-keys")
            if args.profile_later_hand_groups:
                command.append("--profile-later-hand-groups")
            if args.indices is not None:
                command.extend(["--indices", *map(str, args.indices)])
            log = (args.output / f"worker_{wid}.log").open("a", encoding="utf-8")
            logs.append(log)
            commands.append(command)
            processes.append(subprocess.Popen(command, cwd=ROOT, stdout=log,
                                              stderr=subprocess.STDOUT))
        while True:
            docs = [json.loads((args.output / f"worker_{wid}.json").read_text())
                    if (args.output / f"worker_{wid}.json").exists() else {}
                    for wid in range(args.workers)]
            done = sum(int(d.get("completed_items", 0)) for d in docs)
            write_json(args.output / "progress.json", {
                "stage": "p1_d1_column", "status": "running",
                "completed_histories": done, "total_histories": len(triples),
                "elapsed_seconds": time.perf_counter() - started,
                "worker_restarts": restarts})
            codes = [p.poll() for p in processes]
            if any(code not in (None, 0) for code in codes):
                raise RuntimeError(f"P1 responder worker failed: {codes}")
            if all(code == 0 for code in codes) and done == len(triples):
                write_json(args.output / "metrics.json", config | {
                    "seconds_wall_parallel": time.perf_counter() - started})
                write_json(args.output / "progress.json", {
                    "stage": "p1_d1_column", "status": "complete",
                    "completed_histories": done, "total_histories": len(triples)})
                return
            for wid, code in enumerate(codes):
                if code == 0 and int(docs[wid].get("completed_items", 0)) < len(
                        range(wid, len(triples), args.workers)):
                    processes[wid] = subprocess.Popen(
                        commands[wid], cwd=ROOT, stdout=logs[wid],
                        stderr=subprocess.STDOUT)
                    restarts[wid] += 1
            time.sleep(5)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for log in logs:
            log.close()


if __name__ == "__main__":
    main()
