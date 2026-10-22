"""Extend the saved 100-root guarded LP with cheap first-only solves at roots 101–200.

Resume by rerunning the same command. Completed value columns, root policies,
and evaluations are reused. The first 100 saved LP tables are read only.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.serialization import load_policy
from scripts import run_cfr69_guarded_first_response as runner
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout
from scripts.evaluate_cfr69_guard_compare import fixed_score
from scripts.evaluate_cfr69_guard_objective import paired_gain
from scripts.test_cfr69_guard_objective import entered_values, solve_constrained

ACTIVE_OUT: Path | None = None


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temp.replace(path)


def event(out: Path, kind: str, **fields: object) -> None:
    row = {"utc": now(), "event": kind, **fields}
    with (out / "progress.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def status(out: Path, stage: str, **fields: object) -> None:
    save_json(out / "status.json", {"updated_utc": now(), "stage": stage,
                                    "new_roots_total": 100, **fields})


def response_rows(path: Path, roots: list[tuple[int, int]], k: int) -> dict[int, np.ndarray]:
    rows = {}
    for c, r in roots:
        policy = np.load(path / "roots" / f"c{c:02d}_r{r:02d}" /
                         "policy_guard_objective.npy")
        hid, row = runner.make_response_rows((c, r), runner.action_list(r, k), policy)
        rows[hid] = row
    return rows


def evaluate(out: Path, old: dict[int, np.ndarray], new: dict[int, np.ndarray],
             base, spec, opening: np.ndarray, fixed_reps: int,
             d1_reps: int, d1_games: int) -> None:
    rows = {"LP_100": old, "LP_200_first_only": new}
    scores = {}
    for opponent in ("J", "B", "D1"):
        scores[opponent] = {}
        engine = None if opponent == "D1" else BatchedOpeningRollout(
            str(runner.B_PATH), "cuda",
            opponent=str(runner.J_PATH) if opponent == "J" else None)
        for label, policy_rows in rows.items():
            target = out / "evaluation" / f"score_{opponent}_{label}.json"
            if target.exists():
                score = json.loads(target.read_text(encoding="utf-8"))
            elif opponent == "D1":
                runner.EVAL_REPS = d1_reps
                runner.EVAL_GAMES = d1_games
                score, responder = runner.fresh_responder_score(
                    None, spec, opening, policy_rows, base)
                save_json(target, score)
                del responder
                gc.collect()
                torch.cuda.empty_cache()
            else:
                score = fixed_score(engine, spec, opening, policy_rows,
                                    fixed_reps, 8192)
                save_json(target, score)
            scores[opponent][label] = score
            event(out, "evaluated", opponent=opponent, policy=label,
                  p1_win=1.0 - score["p2_win_probability"])
            status(out, "evaluating", opponent=opponent, policy=label,
                   new_roots_solved=100)
        del engine
        gc.collect()
    summary = {name: {
        "baseline_p1_win": 1.0 - pair["LP_100"]["p2_win_probability"],
        "extended_p1_win": 1.0 - pair["LP_200_first_only"]["p2_win_probability"],
        "paired_p1_gain": paired_gain(pair["LP_100"], pair["LP_200_first_only"]),
    } for name, pair in scores.items()}
    save_json(out / "evaluation" / "summary.json", summary)
    status(out, "complete", new_roots_solved=100, scores=summary)
    event(out, "complete", scores=summary)


def main() -> None:
    global ACTIVE_OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--existing", type=Path,
                        default=Path("artifacts/cfr69_guard_objective_20261020_full"))
    parser.add_argument("--start-index", type=int, default=100)
    parser.add_argument("--end-index", type=int, default=200)
    parser.add_argument("--reps", type=int, default=8)
    parser.add_argument("--fixed-eval-reps", type=int, default=16)
    parser.add_argument("--d1-eval-reps", type=int, default=64)
    parser.add_argument("--d1-eval-games", type=int, default=16384)
    parser.add_argument("--skip-evaluation", action="store_true")
    args = parser.parse_args()
    if not (100 <= args.start_index < args.end_index <= 200):
        raise ValueError("Select roots within the second balanced hundred")
    if args.reps < 1:
        raise ValueError("--reps must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    ACTIVE_OUT = args.out
    runner.RUN = args.out
    runner.VALUE_REPS = args.reps
    torch.set_num_threads(1)
    torch.cuda.set_device(0)

    panel_doc = json.loads(runner.PANEL_PATH.read_text(encoding="utf-8"))
    panel = [(int(item["c"]), int(item["r"])) for item in
             panel_doc["panels"]["200"]["roots"]]
    old_panel, new_panel = panel[:100], panel[args.start_index:args.end_index]
    opening = np.load(runner.P22_PATH).astype(np.float32)
    base, spec = load_policy(str(runner.B_PATH))
    base.device = torch.device("cuda")
    base.model_p1.to(base.device)
    base.model_p2.to(base.device)
    base.eval()
    br = BatchedLimitedBestResponse(base, depth=1)
    old_rows = response_rows(args.existing, old_panel, br.k)
    if len(old_rows) != 100 or any(((1 << c) | (1 << r)) in old_rows for c, r in new_panel):
        raise AssertionError("Saved LP panel does not match the balanced second hundred")
    b_hash = hashlib.sha256((runner.B_PATH / "metadata.json").read_bytes() +
                            (runner.B_PATH / "blobs.npz").read_bytes()).hexdigest()
    source_hash = runner.responder_source_hash(
        hashlib.sha256(runner.P22_PATH.read_bytes()).hexdigest() + b_hash,
        "R3", {}, first_only=True)
    manifest = {"created_utc": now(), "instance_id": "55757575",
                "base_policy": "P22 opening; saved 100-root guarded LP; new-root LP; B elsewhere and later",
                "new_root_indices": [args.start_index, args.end_index],
                "new_root_menu": ["B", "J", "Call", "R3_first_only"],
                "responder_source": "P22+B at new roots; first P2 suffix choice only, then B",
                "guard": "per-P2-hand entered-game bound versus B on this four-option menu",
                "value_reps": args.reps, "fixed_eval_reps": args.fixed_eval_reps,
                "d1_eval_reps": args.d1_eval_reps,
                "d1_eval_games": args.d1_eval_games,
                "existing": str(args.existing), "panel_source": str(runner.PANEL_PATH),
                "P22_sha256": hashlib.sha256(runner.P22_PATH.read_bytes()).hexdigest(),
                "B_sha256": b_hash,
                "old_policy_rows": len(old_rows)}
    manifest_path = args.out / "manifest.json"
    if manifest_path.exists():
        prior = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key in ("new_root_indices", "new_root_menu", "value_reps", "P22_sha256", "B_sha256"):
            if prior[key] != manifest[key]:
                raise ValueError(f"Resume manifest mismatch: {key}")
    else:
        save_json(manifest_path, manifest)
    event(args.out, "run_started_or_resumed", root_range=[args.start_index, args.end_index])

    engines = {"B": runner.menu_engine("B", runner.B_PATH, opening),
               "J": runner.menu_engine("J", runner.B_PATH, opening)}
    frozen = runner.OverlayResponder(base, opening, {}, cache_size=300_000)
    engines["R3"] = runner.menu_engine("R3", runner.B_PATH, opening, responder=frozen)
    truth = np.stack(br.truth)
    deal = np.asarray([[adjustment_factor(spec, (), h0) * adjustment_factor(spec, h0, h1)
                        for h1 in br.hands] for h0 in br.hands], dtype=np.float64)

    for offset, (c, r) in enumerate(new_panel):
        index = args.start_index + offset
        root_dir = args.out / "roots" / f"c{c:02d}_r{r:02d}"
        result_path = root_dir / "summary.json"
        if result_path.exists():
            status(args.out, "solving", root_index=index,
                   new_roots_solved=offset + 1, current_root=[c, r])
            continue
        started = time.monotonic()
        columns = []
        for name in ("B", "J", "R3"):
            status(args.out, "collecting", root_index=index,
                   new_roots_solved=offset, current_root=[c, r], option=name)
            event(args.out, "collecting_root_option", root_index=index,
                  root=[c, r], option=name)
            column = runner.collect_root(c, r, name, engines[name], br, opening,
                                         args.out, seed_offset=0,
                                         source_hash=source_hash if name == "R3" else b_hash)
            columns.append(np.asarray(column))
        actions = runner.action_list(r, br.k)
        call = np.empty_like(columns[0])
        call[0] = np.where(truth[r], -1.0, 1.0)
        for ai, claim in enumerate(actions[1:], start=1):
            call[ai] = np.where(truth[claim], 1.0, -1.0)
        values = np.stack([columns[0], columns[1], call, columns[2]], axis=-1)
        chance = deal * opening[:, c, None]
        blueprint = np.asarray(br._probs((1 << c) | (1 << r))
                               [:, runner.action_columns(actions)], dtype=np.float64)
        blueprint /= np.maximum(blueprint.sum(axis=1, keepdims=True), 1e-30)
        outside = runner.root_outside(values, chance, blueprint)
        status(args.out, "solving", root_index=index,
               new_roots_solved=offset, current_root=[c, r])
        policy, lp = solve_constrained(values, chance, outside, 1e-6, 900)
        mass = chance.sum(axis=0)
        active = mass > 1e-15
        entered_b = entered_values(values, chance, blueprint)
        entered_new = entered_values(values, chance, policy)
        gap = -entered_new[active] - outside[active]
        if not np.allclose(policy.sum(axis=1), 1.0, atol=1e-5):
            raise AssertionError("LP policy is not normalized")
        if gap.max(initial=0.0) > 1.1e-5:
            raise AssertionError(f"Guard violation at {(c, r)}: {gap.max()}")
        root_dir.mkdir(parents=True, exist_ok=True)
        np.save(root_dir / "policy_guard_objective.npy", policy.astype(np.float32))
        summary = {"root_index": index, "root": [c, r], "actions": len(actions),
                   "menu": manifest["new_root_menu"],
                   "entered_p1_B": float(np.dot(entered_b, mass) / mass.sum()),
                   "entered_p1_LP": float(np.dot(entered_new, mass) / mass.sum()),
                   "mean_tv_from_B": float(.5 * np.abs(policy - blueprint).sum(axis=1).mean()),
                   "max_p2_excess_over_B": float(gap.max(initial=0.0)),
                   "elapsed_seconds": time.monotonic() - started, **lp}
        save_json(result_path, summary)
        status(args.out, "collecting", root_index=index,
               new_roots_solved=offset + 1, current_root=[c, r])
        event(args.out, "root_solved", **summary)

    if args.start_index != 100 or args.end_index != 200 or args.skip_evaluation:
        status(args.out, "selected_roots_complete", new_roots_solved=len(new_panel))
        return
    new_rows = dict(old_rows)
    new_rows.update(response_rows(args.out, panel[100:200], br.k))
    if len(new_rows) != 200:
        raise AssertionError("Extended policy does not contain 200 public roots")
    status(args.out, "evaluating", new_roots_solved=100)
    evaluate(args.out, old_rows, new_rows, base, spec, opening,
             args.fixed_eval_reps, args.d1_eval_reps, args.d1_eval_games)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if ACTIVE_OUT is not None:
            status(ACTIVE_OUT, "error", error=repr(exc), traceback=traceback.format_exc())
            event(ACTIVE_OUT, "error", error=repr(exc))
        raise
