"""Batched external-sampling CFR+ through P1's first response, with stored suffix values.

The chance deal is sampled correctly. A traverser's actions are expanded and
the other player's actions are sampled. Within a batch, regret increments are
aggregated by information set before the CFR+ nonnegative projection.
"""
from __future__ import annotations

import argparse
from itertools import combinations
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.serialization import load_policy
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution
from scripts.benchmark_cfr69_batched_p2_depth3 import triple_index


@torch.inference_mode()
def fallback_policy_rows(engine: BatchedOpeningRollout, actor: int,
                         histories: np.ndarray, batch_size: int = 2048) -> torch.Tensor:
    """Return B probabilities for every hand at each supplied public history."""
    n, k = len(engine.hands), engine.n_claims
    result = torch.empty((len(histories), n, k + 1), device=engine.device)
    for first in range(0, len(histories), batch_size):
        stop = min(first + batch_size, len(histories))
        history = torch.zeros((stop - first, k), device=engine.device)
        claims = torch.as_tensor(histories[first:stop].astype(np.int64), device=engine.device)
        if claims.ndim == 1:
            claims = claims[:, None]
        if claims.shape[1]:
            history.scatter_(1, claims, 1.0)
        rows = torch.cat((engine.hand_features[None, :, :].expand(
            stop - first, -1, -1), history[:, None, :].expand(-1, n, -1)), dim=2)
        logits = engine.model[actor](rows.reshape(-1, rows.shape[-1]))
        logits = logits.reshape(stop - first, n, k + 1)
        if claims.shape[1] == 0:
            logits[:, :, 0] = -torch.inf
        else:
            last = claims[:, -1]
            logits[:, :, 1:].masked_fill_(
                engine.claim_indices[None, None, :] <= last[:, None, None], -torch.inf)
        result[first:stop] = torch.softmax(logits, dim=2)
    return result


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(temporary, path)


class NestedTableCFR:
    def __init__(self, blueprint: Path, table_dir: Path, seed: int,
                 extra_columns: list[Path] | None = None,
                 brown_strength: float = 0.0, brown_cache: Path | None = None,
                 leaf_columns: list[Path] | None = None, seed_prefix: Path | None = None):
        torch.set_num_threads(1)
        self.engine = BatchedOpeningRollout(str(blueprint), "cuda")
        _, spec = load_policy(str(blueprint))
        self.pairs, self.weights = deal_distribution(spec, self.engine.hands)
        saved_pairs = np.load(table_dir / "hand_pairs.npy")
        if not np.array_equal(self.pairs, saved_pairs):
            raise ValueError("Hand-pair order differs from leaf table")
        public_indices = np.load(table_dir / "public_indices.npy")
        if not np.array_equal(public_indices, np.arange(52394)):
            raise ValueError("Leaf table is not complete or is in the wrong public order")
        mm = np.load(leaf_columns[0] if leaf_columns else table_dir / "values.npy", mmap_mode="r")
        if mm.shape != ((52394, len(self.pairs)) if leaf_columns else (52394, len(self.pairs), 2)):
            raise ValueError(f"Unexpected leaf table shape: {mm.shape}")
        extra_columns = extra_columns or []
        dtype = torch.from_numpy(np.empty((), dtype=mm.dtype)).dtype
        if leaf_columns and (extra_columns or brown_strength):
            raise ValueError('Explicit columns cannot be mixed with legacy columns or Brown offsets')
        base_count = 1 if leaf_columns else 2
        extra_columns = list(leaf_columns[1:]) if leaf_columns else extra_columns
        self.leaf = torch.empty((*mm.shape[:2], base_count + len(extra_columns)),
                                dtype=dtype, device="cuda")
        for first in range(0, len(mm), 4096):
            stop = min(first + 4096, len(mm))
            chunk = torch.from_numpy(np.array(mm[first:stop])).to(device="cuda")
            self.leaf[first:stop, :, :base_count].copy_(chunk.unsqueeze(-1) if leaf_columns else chunk)
        for column_index, extra_column in enumerate(extra_columns, start=base_count):
            extra = np.load(extra_column, mmap_mode="r")
            if extra.shape != (52394, len(self.pairs)) or extra.dtype != mm.dtype:
                raise ValueError(f"Unexpected extra-column shape or dtype: {extra.shape}, {extra.dtype}")
            for first in range(0, len(extra), 4096):
                stop = min(first + 4096, len(extra))
                self.leaf[first:stop, :, column_index].copy_(
                    torch.from_numpy(np.array(extra[first:stop])).to(device="cuda"))
        self.menu_options = self.leaf.shape[-1] + 1
        self.k = self.engine.n_claims
        self.n = len(self.engine.hands)
        self.public3 = triple_index(self.k)
        self.pair_index = torch.full((self.n, self.n), -1, dtype=torch.int32, device="cuda")
        h0t = torch.as_tensor(self.pairs[:, 0], device="cuda", dtype=torch.long)
        h1t = torch.as_tensor(self.pairs[:, 1], device="cuda", dtype=torch.long)
        self.pair_index[h0t, h1t] = torch.arange(len(self.pairs), device="cuda", dtype=torch.int32)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.pair_weights = self.weights
        self.iteration = 0

        public2 = np.asarray(list(combinations(range(self.k), 2)), dtype=np.uint8)
        self.response_public = torch.full((self.k, self.k), -1, device="cuda", dtype=torch.int32)
        cr = torch.as_tensor(public2.astype(np.int64), device="cuda")
        self.response_public[cr[:, 0], cr[:, 1]] = torch.arange(len(public2), device="cuda", dtype=torch.int32)
        opening_history = np.empty((1, 0), dtype=np.uint8)
        self.open_fallback = fallback_policy_rows(self.engine, 0, opening_history)[0, :, 1:]
        self.response_fallback = fallback_policy_rows(self.engine, 0, public2).reshape(-1, self.k + 1)
        p2_first_history = np.arange(self.k, dtype=np.uint8)[:, None]
        self.p2_first_fallback = fallback_policy_rows(self.engine, 1,
                                                     p2_first_history).reshape(-1, self.k + 1)
        if seed_prefix is not None:
            from liars_poker.training.frozen_prefix import load_p1_prefix
            _, tables = load_p1_prefix(seed_prefix, 'cuda')
            self.open_fallback = tables[0]
            self.response_fallback = tables[1].reshape(-1, self.k + 1)

        self.open_regret = torch.zeros((self.n, self.k), device="cuda")
        self.open_average = torch.zeros_like(self.open_regret)
        self.response_regret = torch.zeros_like(self.response_fallback)
        self.response_average = torch.zeros_like(self.response_fallback)
        self.p2_first_regret = torch.zeros_like(self.p2_first_fallback)
        self.p2_first_average = torch.zeros_like(self.p2_first_fallback)
        self.menu_regret = torch.zeros((52394 * self.n, self.menu_options), device="cuda")
        self.menu_average = torch.zeros_like(self.menu_regret)
        self.menu_fallback = torch.full((self.menu_options,), 1.0 / self.menu_options,
                                        device="cuda")
        self.leaf_flat = self.leaf.reshape(-1, self.menu_options - 1)
        self.brown_strength = float(brown_strength)
        self.brown_offsets = None
        if not 0 <= self.brown_strength <= 1:
            raise ValueError("Brown strength must be in [0,1]")
        if self.brown_strength:
            from scripts.cfr69_brown_adjustment import prepare_offsets
            if brown_cache is None:
                raise ValueError("Adjusted solves require an explicit offset cache")
            self.brown_offsets = prepare_offsets(self, blueprint, table_dir,
                                                 extra_columns, brown_cache)

    @staticmethod
    def strategy(regret: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
        positive = regret.clamp_min(0)
        mass = positive.sum(dim=-1, keepdim=True)
        return torch.where(mass > 0, positive / mass.clamp_min(1e-30), fallback)

    def deals(self, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        pair = self.pairs[self.rng.choice(len(self.pairs), size=count, p=self.pair_weights)]
        return (torch.as_tensor(pair[:, 0].astype(np.int64), device="cuda"),
                torch.as_tensor(pair[:, 1].astype(np.int64), device="cuda"))

    def leaf_values(self, c: torch.Tensor, r: torch.Tensor, a: torch.Tensor,
                    h0: torch.Tensor, h1: torch.Tensor) -> torch.Tensor:
        public = self.public3[c, r, a].long()
        pair = self.pair_index[h0, h1].long()
        if bool((pair < 0).any()):
            raise AssertionError("Incompatible hand pair was queried")
        values = self.leaf_flat[public * len(self.pairs) + pair].float()
        if self.brown_strength:
            values = values + self.brown_strength * self.brown_offsets[public, h1]
        return values

    def p1_batch(self, count: int, value_batch: int = 500_000,
                 response_delta: torch.Tensor | None = None,
                 open_delta: torch.Tensor | None = None) -> dict:
        """Expand P1 opening and first response; sample P2's two decisions."""
        h0, h1 = self.deals(count)
        k, n = self.k, self.n
        h0c = h0[:, None].expand(-1, k).reshape(-1)
        h1c = h1[:, None].expand(-1, k).reshape(-1)
        c = torch.arange(k, device="cuda").repeat(count)
        first_row = c * n + h1c
        p2_probs = self.strategy(self.p2_first_regret[first_row],
                                 self.p2_first_fallback[first_row])
        self.p2_first_average.index_add_(0, first_row, self.iteration * p2_probs)
        sampled = torch.multinomial(p2_probs, 1).squeeze(1)
        root_values = torch.empty(count * k, device="cuda")
        called = sampled == 0
        truth_c = self.engine.truth[c[called], h0c[called], h1c[called]]
        root_values[called] = torch.where(truth_c, 1.0, -1.0)
        active = torch.nonzero(~called).squeeze(1)
        ra = sampled[active] - 1
        ca, h0a, h1a = c[active], h0c[active], h1c[active]
        response_row = self.response_public[ca, ra].long() * n + h0a
        p1_probs = self.strategy(self.response_regret[response_row],
                                 self.response_fallback[response_row])
        truth_r = self.engine.truth[ra, h0a, h1a]
        response_values = torch.zeros_like(p1_probs)
        response_values[:, 0] = torch.where(truth_r, -1.0, 1.0)

        legal = self.engine.claim_indices[None, :] > ra[:, None]
        rows, actions = torch.nonzero(legal, as_tuple=True)
        menu_rows = 0
        for first in range(0, len(rows), value_batch):
            stop = min(first + value_batch, len(rows))
            rr, aa = rows[first:stop], actions[first:stop]
            hh0, hh1 = h0a[rr], h1a[rr]
            values = self.leaf_values(ca[rr], ra[rr], aa, hh0, hh1)
            call = torch.where(self.engine.truth[aa, hh0, hh1], 1.0, -1.0)
            all_values = torch.column_stack((values, call))
            public = self.public3[ca[rr], ra[rr], aa].long()
            menu_row = public * n + hh1
            probs = self.strategy(self.menu_regret[menu_row], self.menu_fallback)
            self.menu_average.index_add_(0, menu_row, self.iteration * probs)
            option = torch.multinomial(probs, 1).squeeze(1)
            response_values[rr, aa + 1] = all_values.gather(1, option[:, None]).squeeze(1)
            menu_rows += len(rr)

        response_mean = (p1_probs * response_values).sum(dim=1)
        delta = response_values - response_mean[:, None]
        delta[:, 1:] *= legal
        (self.response_regret if response_delta is None else response_delta).index_add_(
            0, response_row, delta)
        if response_delta is None:
            self.response_regret.clamp_min_(0)
        root_values[active] = response_mean

        roots = root_values.reshape(count, k)
        p1_open = self.strategy(self.open_regret[h0], self.open_fallback[h0])
        open_mean = (p1_open * roots).sum(dim=1)
        (self.open_regret if open_delta is None else open_delta).index_add_(
            0, h0, roots - open_mean[:, None])
        if open_delta is None:
            self.open_regret.clamp_min_(0)
        return {"roots": count, "response_nodes": int(len(active)),
                "leaf_rows": menu_rows, "mean_p1_value": float(open_mean.mean())}

    def p2_batch(self, count: int, value_batch: int = 500_000,
                 first_delta: torch.Tensor | None = None,
                 menu_delta: torch.Tensor | None = None) -> dict:
        """Sample P1 opening/response; expand P2's first reply and cut menu."""
        h0, h1 = self.deals(count)
        k, n = self.k, self.n
        open_probs = self.strategy(self.open_regret[h0], self.open_fallback[h0])
        self.open_average.index_add_(0, h0, self.iteration * open_probs)
        c = torch.multinomial(open_probs, 1).squeeze(1)
        first_row = c * n + h1
        first_probs = self.strategy(self.p2_first_regret[first_row],
                                    self.p2_first_fallback[first_row])
        first_values = torch.zeros_like(first_probs)
        truth_c = self.engine.truth[c, h0, h1]
        first_values[:, 0] = torch.where(truth_c, -1.0, 1.0)

        legal_first = self.engine.claim_indices[None, :] > c[:, None]
        rows, r = torch.nonzero(legal_first, as_tuple=True)
        cr, hh0, hh1 = c[rows], h0[rows], h1[rows]
        response_row = self.response_public[cr, r].long() * n + hh0
        p1_response = self.strategy(self.response_regret[response_row],
                                    self.response_fallback[response_row])
        self.response_average.index_add_(0, response_row, self.iteration * p1_response)
        sampled = torch.multinomial(p1_response, 1).squeeze(1)
        first_raise_values = torch.empty(len(rows), device="cuda")
        p1_called = sampled == 0
        truth_r = self.engine.truth[r[p1_called], hh0[p1_called], hh1[p1_called]]
        first_raise_values[p1_called] = torch.where(truth_r, 1.0, -1.0)

        active = torch.nonzero(~p1_called).squeeze(1)
        menu_increment = torch.zeros_like(self.menu_regret) if menu_delta is None else menu_delta
        for first in range(0, len(active), value_batch):
            stop = min(first + value_batch, len(active))
            idx = active[first:stop]
            aa = sampled[idx] - 1
            h0a, h1a = hh0[idx], hh1[idx]
            values = self.leaf_values(cr[idx], r[idx], aa, h0a, h1a)
            call = torch.where(self.engine.truth[aa, h0a, h1a], 1.0, -1.0)
            menu_values = -torch.column_stack((values, call))
            public = self.public3[cr[idx], r[idx], aa].long()
            menu_row = public * n + h1a
            menu_probs = self.strategy(self.menu_regret[menu_row], self.menu_fallback)
            menu_mean = (menu_probs * menu_values).sum(dim=1)
            menu_increment.index_add_(0, menu_row,
                                      menu_values - menu_mean[:, None])
            first_raise_values[idx] = menu_mean
        if menu_delta is None:
            self.menu_regret.add_(menu_increment).clamp_min_(0)
        first_values[rows, r + 1] = first_raise_values

        first_mean = (first_probs * first_values).sum(dim=1)
        delta = first_values - first_mean[:, None]
        delta[:, 1:] *= legal_first
        (self.p2_first_regret if first_delta is None else first_delta).index_add_(
            0, first_row, delta)
        if first_delta is None:
            self.p2_first_regret.clamp_min_(0)
        return {"roots": count, "first_raise_edges": int(len(rows)),
                "menu_nodes": int(len(active)), "mean_p2_value": float(first_mean.mean())}

    def export_p1(self, output: Path) -> dict:
        output.mkdir(parents=True, exist_ok=True)
        with torch.inference_mode():
            opening = self.strategy(self.open_average, self.open_fallback)
            response = self.strategy(self.response_average,
                                     self.response_fallback).reshape(-1, self.n, self.k + 1)
            np.save(output / "opening.npy", opening.cpu().numpy())
            np.save(output / "response.npy", response.cpu().numpy())
            summary = {"opening_rows": self.n, "response_public_histories": len(response),
                       "opening_average_mass": float(self.open_average.sum()),
                       "response_average_rows_visited": int((self.response_average.sum(1)>0).sum())}
            write_json(output / "complete.json", summary)
            return summary

    def checkpoint(self, output: Path) -> None:
        payload = {"iteration": self.iteration, "numpy_rng": self.rng.bit_generator.state,
                   "torch_rng": torch.get_rng_state(),
                   "cuda_rng": torch.cuda.get_rng_state(),
                   "arrays": {name: getattr(self, name).cpu() for name in (
                       "open_regret", "open_average", "response_regret", "response_average",
                       "p2_first_regret", "p2_first_average", "menu_regret", "menu_average")}}
        temporary = output / "checkpoint.tmp"
        torch.save(payload, temporary)
        os.replace(temporary, output / "checkpoint.pt")

    def resume(self, output: Path) -> None:
        state = torch.load(output / "checkpoint.pt", map_location="cpu",
                           weights_only=True)
        self.iteration = int(state["iteration"])
        self.rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        for name, value in state["arrays"].items():
            target = getattr(self, name)
            if target.shape != value.shape:
                raise ValueError(f"Checkpoint shape differs for {name}")
            target.copy_(value.to(device="cuda"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--extra-column", type=Path, action="append", default=[],
                        help="Add one fixed P2 continuation value per three-claim leaf; repeatable")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--leaf-column", type=Path, action="append", default=[],
                        help="Explicit P1-value columns; CALL is added exactly")
    parser.add_argument("--seed-prefix", type=Path, help="Fallback P1 prefix for unvisited rows")
    parser.add_argument("--roots-per-player", type=int, default=10_000_000)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--microbatches-per-iteration", type=int, default=1,
                        help="Aggregate this many batches before each CFR+ regret projection")
    parser.add_argument("--microbatch-schedule", type=str,
                        help="Increasing sampling schedule, e.g. 2x1000,3x1000,4x1000,5x1000; "
                             "sets the iteration and root targets")
    parser.add_argument("--value-batch", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--snapshot-every", type=int, default=1000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--brown-strength", type=float, default=0.0)
    parser.add_argument("--brown-cache", type=Path)
    args = parser.parse_args()
    if args.batch < 1 or args.microbatches_per_iteration < 1 or args.roots_per_player < 1:
        parser.error("Batch, microbatch count, and root target must be positive")
    if args.microbatch_schedule:
        iteration_microbatches = []
        for stage in args.microbatch_schedule.split(","):
            try:
                microbatches, iterations = (int(part) for part in stage.split("x"))
            except ValueError:
                parser.error("Each microbatch schedule stage must be COUNTxITERATIONS")
            if microbatches < 1 or iterations < 1:
                parser.error("Microbatch schedule counts and iterations must be positive")
            iteration_microbatches.extend([microbatches] * iterations)
        args.roots_per_player = args.batch * sum(iteration_microbatches)
    else:
        roots_per_iteration = args.batch * args.microbatches_per_iteration
        total_batches = (args.roots_per_player + roots_per_iteration - 1) // roots_per_iteration
        iteration_microbatches = [args.microbatches_per_iteration] * total_batches
    total_batches = len(iteration_microbatches)
    iteration_roots = [args.batch * count for count in iteration_microbatches]
    if not args.microbatch_schedule:
        iteration_roots[-1] = args.roots_per_player - sum(iteration_roots[:-1])
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    solver = NestedTableCFR(args.blueprint, args.table, args.seed, args.extra_column,
                            args.brown_strength, args.brown_cache,
                            args.leaf_column or None, args.seed_prefix)
    elapsed_before = 0.0
    if args.resume:
        solver.resume(args.output)
        prior = json.loads((args.output / "progress.json").read_text(encoding="utf-8"))
        if prior.get("brown_strength", 0.0) != args.brown_strength:
            raise ValueError("Cannot resume with a different Brown adjustment")
        if (prior.get("batch_size", args.batch) != args.batch or
                prior.get("microbatch_schedule") != args.microbatch_schedule or
                (not args.microbatch_schedule and
                 prior.get("microbatches_per_iteration", 1) != args.microbatches_per_iteration) or
                prior["target_roots"] != args.roots_per_player):
            raise ValueError("Resume batch settings or root target differ from checkpoint")
        elapsed_before = float(prior["elapsed_seconds"])
    completed = sum(iteration_roots[:solver.iteration])
    open_delta = torch.zeros_like(solver.open_regret)
    response_delta = torch.zeros_like(solver.response_regret)
    first_delta = torch.zeros_like(solver.p2_first_regret)
    menu_delta = torch.zeros_like(solver.menu_regret)
    for batch in range(solver.iteration, total_batches):
        solver.iteration = batch + 1
        microbatches_this_iteration = iteration_microbatches[batch]
        roots_this_iteration = iteration_roots[batch]
        open_delta.zero_()
        response_delta.zero_()
        first_delta.zero_()
        menu_delta.zero_()
        p1 = p2 = None
        p1_remaining = roots_this_iteration
        for _ in range(microbatches_this_iteration):
            count = min(args.batch, p1_remaining)
            if count <= 0:
                break
            p1 = solver.p1_batch(count, args.value_batch,
                                 response_delta=response_delta, open_delta=open_delta)
            completed += count
            p1_remaining -= count
        solver.response_regret.add_(response_delta).clamp_min_(0)
        solver.open_regret.add_(open_delta).clamp_min_(0)
        remaining = roots_this_iteration
        while remaining > 0:
            count = min(args.batch, remaining)
            p2 = solver.p2_batch(count, args.value_batch,
                                 first_delta=first_delta, menu_delta=menu_delta)
            remaining -= count
        solver.menu_regret.add_(menu_delta).clamp_min_(0)
        solver.p2_first_regret.add_(first_delta).clamp_min_(0)
        if (batch + 1) % args.log_every == 0 or batch + 1 == total_batches:
            torch.cuda.synchronize()
            progress = {"stage": "solve", "status": "complete" if batch+1==total_batches else "running",
                        "completed_roots": completed, "target_roots": args.roots_per_player,
                        "batches": batch + 1, "batch_size": args.batch,
                        "microbatches_per_iteration": microbatches_this_iteration,
                        "microbatch_schedule": args.microbatch_schedule,
                        "menu_options": solver.menu_options,
                        "brown_strength": args.brown_strength,
                        "elapsed_seconds": elapsed_before + time.perf_counter()-started,
                        "message": f"P1 {p1['leaf_rows']:,} leaf lookups; P2 {p2['menu_nodes']:,} menu nodes in last batch",
                        "last_p1": p1, "last_p2": p2}
            write_json(args.output / "progress.json", progress)
            if (batch + 1) % args.checkpoint_every == 0 or batch + 1 == total_batches:
                solver.checkpoint(args.output)
            if (batch + 1) % args.snapshot_every == 0 or batch + 1 == total_batches:
                progress["snapshot"] = solver.export_p1(args.output / f"snapshot_{batch+1:05d}")
            print(json.dumps(progress), flush=True)


if __name__ == "__main__":
    main()
