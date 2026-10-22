"""Compare full R1 with first-only R1 in the guarded P01 -> P02 update.

The source run supplies fixed B/J/R0/full-R1 columns and the P01 response.
This sidecar collects only first-only R1 values, then solves the same guarded
100-root games with that replacement and scores the candidate against a fresh
full depth-one responder. It never modifies the source run.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.serialization import load_policy
from scripts import run_cfr69_guarded_first_response as runner


def save_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--value-reps", type=int, default=8)
    parser.add_argument("--eval-reps", type=int, default=64)
    parser.add_argument("--eval-games", type=int, default=16384)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runner.RUN = args.out
    runner.VALUE_REPS = args.value_reps
    runner.EVAL_REPS = args.eval_reps
    runner.EVAL_GAMES = args.eval_games
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    save_json(args.out / "manifest.json", {
        "source": str(args.source), "source_policy": "P01",
        "comparison": "full R1 versus R1 at first P2 suffix decision then B",
        "value_reps": args.value_reps, "eval_reps": args.eval_reps,
        "eval_games": args.eval_games,
        "menu": ["B", "J", "Call", "R0", "R1_first_only"],
    })

    panel_doc = json.loads(runner.PANEL_PATH.read_text(encoding="utf-8"))
    panel = [(int(x["c"]), int(x["r"]))
             for x in panel_doc["panels"]["100"]["roots"]]
    opening = np.load(runner.P22_PATH).astype(np.float32)
    base_policy, spec = load_policy(str(runner.B_PATH))
    base_policy.device = torch.device("cuda")
    base_policy.model_p1.to(base_policy.device)
    base_policy.model_p2.to(base_policy.device)
    base_policy.eval()
    base_br = BatchedLimitedBestResponse(base_policy, depth=1)
    actions_by_root = {root: runner.action_list(root[1], base_br.k)
                       for root in panel}
    p01_rows = runner.saved_response_rows(
        args.source, panel, actions_by_root, 1)
    responder = runner.OverlayResponder(
        base_policy, opening, p01_rows, cache_size=300_000)
    engine = runner.menu_engine(
        "R1_first_only", runner.B_PATH, opening, responder=responder)
    source_hash = runner.responder_source_hash(
        "P01_first_only", "R1_first_only", p01_rows)
    original_prefix = runner.run_prefix

    def first_only_prefix(*prefix_args, **prefix_kwargs):
        return original_prefix(
            *prefix_args, **prefix_kwargs, responder_first_only=True)

    runner.run_prefix = first_only_prefix
    started = time.monotonic()
    for index, (c, r) in enumerate(panel, start=1):
        runner.collect_root(
            c, r, "R1_first_only", engine, base_br, opening, args.out,
            seed_offset=10000, source_hash=source_hash)
        save_json(args.out / "status.json", {
            "stage": "collecting_first_only_column",
            "completed_roots": index, "total_roots": len(panel),
            "elapsed_seconds": time.monotonic() - started,
            "responder_choices": len(engine.later_choices),
        })
        print(json.dumps({"completed_roots": index, "total_roots": len(panel),
                          "elapsed_seconds": round(time.monotonic() - started, 2)}),
              flush=True)
    collection_seconds = time.monotonic() - started
    runner.run_prefix = original_prefix
    del engine, responder
    gc.collect()
    torch.cuda.empty_cache()

    deal = np.asarray([
        [adjustment_factor(spec, (), h0) * adjustment_factor(spec, h0, h1)
         for h1 in base_br.hands] for h0 in base_br.hands], dtype=np.float64)
    truth = np.stack(base_br.truth)
    solve_started = time.monotonic()
    policy_tv = []
    leaf_abs_sum = 0.0
    leaf_abs_n = 0
    for index, (c, r) in enumerate(panel, start=1):
        source_root = args.source / "roots" / f"c{c:02d}_r{r:02d}"
        output_root = args.out / "roots" / f"c{c:02d}_r{r:02d}"
        actions = actions_by_root[(c, r)]
        chance = deal * opening[:, c, None]
        call = np.empty((len(actions), base_br.n, base_br.n), np.float32)
        call[0] = np.where(truth[r], -1.0, 1.0)
        for ai, action in enumerate(actions[1:], start=1):
            call[ai] = np.where(truth[action], 1.0, -1.0)
        b = np.load(source_root / "column_B.npy", mmap_mode="r")
        j = np.load(source_root / "column_J.npy", mmap_mode="r")
        r0 = np.load(source_root / "column_R0.npy", mmap_mode="r")
        full = np.load(source_root / "column_R1.npy", mmap_mode="r")
        first = np.load(output_root / "column_R1_first_only.npy", mmap_mode="r")
        support = chance > 0
        leaf_abs_sum += float(np.abs(first[1:] - full[1:])[:, support].sum())
        leaf_abs_n += (len(actions) - 1) * int(np.count_nonzero(support))
        values = np.stack([b, j, call, r0, first], axis=-1)
        blueprint = np.asarray(
            base_br._probs((1 << c) | (1 << r))[:, runner.action_columns(actions)],
            dtype=np.float32)
        blueprint /= np.maximum(blueprint.sum(axis=1, keepdims=True), 1e-30)
        outside = runner.root_outside(values, chance, blueprint)
        policy, guard, _ = runner.solve_guarded(
            values, chance, blueprint, outside)
        np.save(output_root / "policy_P02.npy", policy)
        original_policy = np.load(source_root / "policy_P02.npy")
        policy_tv.append(float(0.5 * np.abs(policy - original_policy).sum(axis=1).mean()))
        if index % 10 == 0:
            save_json(args.out / "status.json", {
                "stage": "solving", "completed_roots": index,
                "total_roots": len(panel),
                "collection_seconds": collection_seconds,
                "solve_elapsed_seconds": time.monotonic() - solve_started,
            })
            print(json.dumps({"solved_roots": index}), flush=True)
    solve_seconds = time.monotonic() - solve_started
    save_json(args.out / "comparison.json", {
        "collection_seconds": collection_seconds,
        "solve_seconds": solve_seconds,
        "mean_abs_first_only_minus_full_leaf_value": leaf_abs_sum / leaf_abs_n,
        "supported_raised_leaf_entries": leaf_abs_n,
        "mean_policy_tv_from_full_P02_unweighted": float(np.mean(policy_tv)),
    })

    del base_br
    gc.collect()
    torch.cuda.empty_cache()
    response_rows = runner.saved_response_rows(
        args.out, panel, actions_by_root, 2)
    save_json(args.out / "status.json", {
        "stage": "evaluating_full_d1", "completed_roots": len(panel),
        "total_roots": len(panel), "collection_seconds": collection_seconds,
        "solve_seconds": solve_seconds,
    })
    score, fresh = runner.fresh_responder_score(
        None, spec, opening, response_rows, base_policy)
    save_json(args.out / "score.json", score)
    del fresh
    gc.collect()
    save_json(args.out / "status.json", {
        "stage": "complete", "completed_roots": len(panel),
        "total_roots": len(panel), "collection_seconds": collection_seconds,
        "solve_seconds": solve_seconds,
        "full_d1_p2_win_probability": score["p2_win_probability"],
    })
    print(json.dumps({"complete": True,
                      "p2_win_probability": score["p2_win_probability"]}),
          flush=True)


if __name__ == "__main__":
    main()
