"""Three-claim CFR+ loop optimizing P2's first reply against P1 suffix menus.

P2 follows B after the cut. P1 chooses B, J, immediate Call, or a frozen
responder at the cut, privately by P1 hand. Both players' earlier decisions
are solved in the same sampled restricted game.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.run_cfr69_nested_table_first import NestedTableCFR, write_json


class P2NestedCFR(NestedTableCFR):
    def __init__(self, blueprint: Path, base_table: Path, p2_table: Path,
                 seed: int, extra_columns: list[Path]):
        super().__init__(blueprint, base_table, seed)
        if not (p2_table / "metrics.json").exists():
            raise ValueError("P2 base continuation table is incomplete")
        menu_paths = [p2_table / "j_vs_b.npy", p2_table / "call_vs_b.npy",
                      *extra_columns]
        shape = (52394, len(self.pairs))
        leaf = torch.empty((*shape, 1 + len(menu_paths)),
                           dtype=self.leaf.dtype, device="cuda")
        leaf[:, :, 0].copy_(self.leaf[:, :, 0])
        for col, path in enumerate(menu_paths, 1):
            mm = np.load(path, mmap_mode="r")
            if mm.shape != shape or mm.dtype != np.float16:
                raise ValueError(f"Unexpected P1 continuation column {path}: "
                                 f"{mm.shape}, {mm.dtype}")
            for first in range(0, shape[0], 4096):
                stop = min(first + 4096, shape[0])
                leaf[first:stop, :, col].copy_(
                    torch.from_numpy(np.array(mm[first:stop])).to("cuda"))
        self.leaf = leaf
        self.leaf_flat = leaf.reshape(-1, leaf.shape[-1])
        self.menu_options = leaf.shape[-1]
        self.menu_regret = torch.zeros((52394 * self.n, self.menu_options), device="cuda")
        self.menu_average = torch.zeros_like(self.menu_regret)
        self.menu_fallback = torch.zeros(self.menu_options, device="cuda")
        self.menu_fallback[0] = 1.0

    def p1_batch(self, count: int, value_batch: int = 500_000,
                 response_delta: torch.Tensor | None = None,
                 open_delta: torch.Tensor | None = None,
                 menu_delta: torch.Tensor | None = None) -> dict:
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
        root_values[called] = torch.where(
            self.engine.truth[c[called], h0c[called], h1c[called]], 1.0, -1.0)
        active = torch.nonzero(~called).squeeze(1)
        ra = sampled[active] - 1
        ca, h0a, h1a = c[active], h0c[active], h1c[active]
        response_row = self.response_public[ca, ra].long() * n + h0a
        p1_probs = self.strategy(self.response_regret[response_row],
                                 self.response_fallback[response_row])
        response_values = torch.zeros_like(p1_probs)
        response_values[:, 0] = torch.where(
            self.engine.truth[ra, h0a, h1a], -1.0, 1.0)
        legal = self.engine.claim_indices[None, :] > ra[:, None]
        rows, actions = torch.nonzero(legal, as_tuple=True)
        menu_target = self.menu_regret if menu_delta is None else menu_delta
        for first in range(0, len(rows), value_batch):
            rr, aa = rows[first:first + value_batch], actions[first:first + value_batch]
            hh0, hh1 = h0a[rr], h1a[rr]
            values = self.leaf_values(ca[rr], ra[rr], aa, hh0, hh1)
            public = self.public3[ca[rr], ra[rr], aa].long()
            menu_row = public * n + hh0
            probs = self.strategy(self.menu_regret[menu_row], self.menu_fallback)
            mean = (probs * values).sum(dim=1)
            menu_target.index_add_(0, menu_row, values - mean[:, None])
            response_values[rr, aa + 1] = mean
        if menu_delta is None:
            self.menu_regret.clamp_min_(0)
        response_mean = (p1_probs * response_values).sum(dim=1)
        response_delta_values = response_values - response_mean[:, None]
        response_delta_values[:, 1:] *= legal
        (self.response_regret if response_delta is None else response_delta).index_add_(
            0, response_row, response_delta_values)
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
        return {"roots": count, "leaf_rows": int(len(rows)),
                "mean_p1_value": float(open_mean.mean())}

    def p2_batch(self, count: int, value_batch: int = 500_000,
                 first_delta: torch.Tensor | None = None) -> dict:
        h0, h1 = self.deals(count)
        k, n = self.k, self.n
        open_probs = self.strategy(self.open_regret[h0], self.open_fallback[h0])
        self.open_average.index_add_(0, h0, self.iteration * open_probs)
        c = torch.multinomial(open_probs, 1).squeeze(1)
        first_row = c * n + h1
        first_probs = self.strategy(self.p2_first_regret[first_row],
                                    self.p2_first_fallback[first_row])
        first_values = torch.zeros_like(first_probs)
        first_values[:, 0] = torch.where(self.engine.truth[c, h0, h1], -1.0, 1.0)
        legal_first = self.engine.claim_indices[None, :] > c[:, None]
        rows, r = torch.nonzero(legal_first, as_tuple=True)
        cr, hh0, hh1 = c[rows], h0[rows], h1[rows]
        response_row = self.response_public[cr, r].long() * n + hh0
        p1_response = self.strategy(self.response_regret[response_row],
                                    self.response_fallback[response_row])
        self.response_average.index_add_(0, response_row, self.iteration * p1_response)
        sampled = torch.multinomial(p1_response, 1).squeeze(1)
        first_raise_values = torch.empty(len(rows), device="cuda")
        called = sampled == 0
        first_raise_values[called] = torch.where(
            self.engine.truth[r[called], hh0[called], hh1[called]], 1.0, -1.0)
        active = torch.nonzero(~called).squeeze(1)
        for first in range(0, len(active), value_batch):
            idx = active[first:first + value_batch]
            aa = sampled[idx] - 1
            h0a, h1a = hh0[idx], hh1[idx]
            values = self.leaf_values(cr[idx], r[idx], aa, h0a, h1a)
            public = self.public3[cr[idx], r[idx], aa].long()
            menu_row = public * n + h0a
            probs = self.strategy(self.menu_regret[menu_row], self.menu_fallback)
            self.menu_average.index_add_(0, menu_row, self.iteration * probs)
            option = torch.multinomial(probs, 1).squeeze(1)
            first_raise_values[idx] = -values.gather(1, option[:, None]).squeeze(1)
        first_values[rows, r + 1] = first_raise_values
        first_mean = (first_probs * first_values).sum(dim=1)
        delta = first_values - first_mean[:, None]
        delta[:, 1:] *= legal_first
        (self.p2_first_regret if first_delta is None else first_delta).index_add_(
            0, first_row, delta)
        if first_delta is None:
            self.p2_first_regret.clamp_min_(0)
        return {"roots": count, "menu_nodes": int(len(active)),
                "mean_p2_value": float(first_mean.mean())}

    def export_p2(self, output: Path) -> dict:
        output.mkdir(parents=True, exist_ok=True)
        average = self.p2_first_average.reshape(self.k, self.n, self.k + 1)
        fallback = self.p2_first_fallback.reshape(self.k, self.n, self.k + 1)
        mass = average.sum(dim=-1, keepdim=True)
        first = torch.where(mass > 0, average / mass.clamp_min(1e-30), fallback)
        first = first.cpu().numpy().astype(np.float32)
        np.save(output / "p2_first.npy", first)
        info = {"cfr_iteration": self.iteration, "p2_suffix": "B",
                "p2_first_visited_rows": int((mass > 0).sum()),
                "p2_first_total_rows": self.k * self.n,
                "p1_menu_options": self.menu_options}
        write_json(output / "complete.json", info)
        return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--base-table", type=Path, required=True)
    ap.add_argument("--p2-table", type=Path, required=True)
    ap.add_argument("--extra-column", type=Path, action="append", default=[])
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=32768)
    ap.add_argument("--microbatch-schedule", default="2x1000,3x1000,4x1000,5x1000")
    ap.add_argument("--value-batch", type=int, default=500000)
    ap.add_argument("--seed", type=int, default=20261023)
    ap.add_argument("--checkpoint-every", type=int, default=50)
    ap.add_argument("--snapshot-every", type=int, default=200)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    schedule = []
    for stage in args.microbatch_schedule.split(","):
        micro, iterations = (int(part) for part in stage.split("x"))
        if micro < 1 or iterations < 1:
            ap.error("Invalid microbatch schedule")
        schedule.extend([micro] * iterations)
    args.output.mkdir(parents=True, exist_ok=True)
    solver = P2NestedCFR(args.blueprint, args.base_table, args.p2_table,
                         args.seed, args.extra_column)
    target_roots = args.batch * sum(schedule)
    if args.resume:
        solver.resume(args.output)
        previous = json.loads((args.output / "progress.json").read_text())
        if (previous["target_roots"] != target_roots or
                previous["microbatch_schedule"] != args.microbatch_schedule or
                previous["menu_options"] != solver.menu_options):
            raise ValueError("P2 solve resume settings differ")
    started = time.perf_counter()
    open_delta = torch.zeros_like(solver.open_regret)
    response_delta = torch.zeros_like(solver.response_regret)
    menu_delta = torch.zeros_like(solver.menu_regret)
    first_delta = torch.zeros_like(solver.p2_first_regret)
    for it in range(solver.iteration, len(schedule)):
        solver.iteration = it + 1
        for delta in (open_delta, response_delta, menu_delta, first_delta):
            delta.zero_()
        for _ in range(schedule[it]):
            solver.p1_batch(args.batch, args.value_batch, response_delta,
                            open_delta, menu_delta)
        solver.open_regret.add_(open_delta).clamp_min_(0)
        solver.response_regret.add_(response_delta).clamp_min_(0)
        solver.menu_regret.add_(menu_delta).clamp_min_(0)
        for _ in range(schedule[it]):
            solver.p2_batch(args.batch, args.value_batch, first_delta)
        solver.p2_first_regret.add_(first_delta).clamp_min_(0)
        if solver.iteration % args.log_every == 0 or solver.iteration == len(schedule):
            progress = {"stage": "p2_solve", "status": "complete" if
                        solver.iteration == len(schedule) else "running",
                        "iteration": solver.iteration, "total_iterations": len(schedule),
                        "completed_roots": args.batch * sum(schedule[:solver.iteration]),
                        "target_roots": target_roots,
                        "microbatch_schedule": args.microbatch_schedule,
                        "menu_options": solver.menu_options,
                        "elapsed_seconds_session": time.perf_counter() - started}
            write_json(args.output / "progress.json", progress)
            if solver.iteration % args.checkpoint_every == 0 or solver.iteration == len(schedule):
                solver.checkpoint(args.output)
            if solver.iteration % args.snapshot_every == 0 or solver.iteration == len(schedule):
                solver.export_p2(args.output / f"snapshot_{solver.iteration:05d}")
            print(json.dumps(progress), flush=True)


if __name__ == "__main__":
    main()
