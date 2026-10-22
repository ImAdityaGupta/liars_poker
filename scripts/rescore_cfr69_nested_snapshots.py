"""Fresh full-game P2 depth-one scores for saved nested CFR+ snapshots."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time
import traceback

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.serialization import load_policy
from scripts import run_cfr69_guarded_first_response as runner
from scripts.evaluate_cfr69_nested_first import load_snapshot
from scripts.run_cfr69_nested_table_first import write_json


def point(iteration: int, score: dict, seconds: float, meta_iteration: int) -> dict:
    p1 = 1.0 - float(score["p2_win_probability"])
    ci = score["p2_win_ci95"]
    return {"meta_iteration": meta_iteration, "cfr_iteration": iteration,
            "p1_win": p1, "p1_win_ci95": [1-float(ci[1]), 1-float(ci[0])],
            "d1_discovered_exploitability": float(score["d1_discovered_exploitability"]),
            "d1_exploitability_ci95": [float(x) for x in score["d1_exploitability_ci95"]],
            "replicates": score["replicates"],
            "games_per_replicate": score["games_per_replicate"],
            "seconds": seconds}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--replicates", type=int, default=8)
    ap.add_argument("--games", type=int, default=8192)
    ap.add_argument("--meta-iteration", type=int, default=1)
    ap.add_argument("--max-iteration", type=int, default=1000)
    ap.add_argument("--snapshot-every", type=int, default=100)
    ap.add_argument("--solve-dir", type=Path)
    ap.add_argument("--follow", action="store_true",
                    help="Score each snapshot as soon as its complete.json appears")
    ap.add_argument("--restore-original-eight", action="store_true",
                    help="Keep the original eight-replicate intermediate scores")
    ap.add_argument("--poll-seconds", type=float, default=5.0)
    args = ap.parse_args()
    if args.replicates < 2 or args.games < 1 or args.snapshot_every < 1 or args.max_iteration < 1:
        ap.error("Need at least two replicates, one game, and positive iteration counts")
    torch.set_num_threads(1)
    out = args.run_root / "snapshot_sweep"
    out.mkdir(parents=True, exist_ok=True)
    solve = args.solve_dir or args.run_root / "solve"
    runner.B_PATH = args.blueprint
    runner.EVAL_REPS = args.replicates
    runner.EVAL_GAMES = args.games
    base, spec = load_policy(str(args.blueprint))
    base.device = torch.device("cuda")
    base.model_p1.to(base.device)
    base.model_p2.to(base.device)
    base.eval()
    n, k = len(runner.OverlayResponder(base, None, {}).hands), len(base.rules.claims)
    iterations = list(range(args.snapshot_every, args.max_iteration + 1,
                            args.snapshot_every))
    if not iterations or iterations[-1] != args.max_iteration:
        iterations.append(args.max_iteration)
    trend_path = out / "trend.json"
    old_trend = json.loads(trend_path.read_text(encoding="utf-8")) if trend_path.exists() else {}
    other_points = [p for p in old_trend.get("points", [])
                    if p.get("meta_iteration") != args.meta_iteration]
    points = {int(p["cfr_iteration"]): p for p in old_trend.get("points", [])
              if p.get("meta_iteration") == args.meta_iteration}
    final_path = args.run_root / "evaluation" / "metrics.json"
    if args.meta_iteration == 1 and final_path.exists():
        final_score = json.loads(final_path.read_text(encoding="utf-8"))["fresh_d1"]["details"]
        if args.restore_original_eight:
            for iteration in range(100, 1000, 100):
                saved = out / f"score_{iteration:04d}.json"
                points[iteration] = json.loads(saved.read_text(encoding="utf-8"))
            points[1000] = point(1000, final_score, float(final_score["seconds"]), 1)
        if (final_score["replicates"] == args.replicates and
                final_score["games_per_replicate"] == args.games):
            points[args.max_iteration] = point(args.max_iteration, final_score,
                                              float(final_score["seconds"]), args.meta_iteration)
    for iteration in iterations:
        saved = out / f"score_m{args.meta_iteration:02d}_{iteration:05d}_r{args.replicates}_g{args.games}.json"
        if saved.exists():
            points[iteration] = json.loads(saved.read_text(encoding="utf-8"))

    def publish():
        write_json(trend_path, {"policy": "P1 opening and first response, then B",
                                "menu": old_trend.get("menu", ["B", "J", "always_call"]),
                                "points": sorted(other_points + list(points.values()),
                                                 key=lambda p: (p["meta_iteration"], p["cfr_iteration"]))})

    def complete_count():
        return sum(p.get("replicates") == args.replicates and
                   p.get("games_per_replicate") == args.games
                   for p in points.values())

    publish()
    for iteration in iterations:
        if (iteration in points and points[iteration].get("replicates") == args.replicates
                and points[iteration].get("games_per_replicate") == args.games):
            continue
        snapshot = solve / f"snapshot_{iteration:05d}"
        if args.follow:
            while not (snapshot / "complete.json").exists():
                progress_path = solve / "progress.json"
                progress = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {}
                if progress.get("status") == "failed":
                    raise RuntimeError("Solve failed before snapshot " + str(iteration))
                write_json(out / "progress.json", {"status": "waiting", "current_cfr_iteration": iteration,
                           "completed": complete_count(), "total": len(iterations),
                           "message": f"Waiting for CFR+ snapshot {iteration}"})
                time.sleep(args.poll_seconds)
        elif not (snapshot / "response.npy").exists():
            raise FileNotFoundError(snapshot / "response.npy")
        runner.RUN = out / f"logs_{iteration:04d}"
        runner.RUN.mkdir(parents=True, exist_ok=True)
        write_json(out / "progress.json", {"status": "running", "current_cfr_iteration": iteration,
                   "completed": complete_count(), "total": len(iterations),
                   "message": f"Building fresh P2 depth-one responder for CFR+ snapshot {iteration}"})
        started = time.perf_counter()
        try:
            opening, rows = load_snapshot(snapshot, n, k)
            score, br = runner.fresh_responder_score(None, spec, opening, rows, base)
            elapsed = time.perf_counter()-started
            points[iteration] = point(iteration, score, elapsed, args.meta_iteration)
            write_json(out / f"score_m{args.meta_iteration:02d}_{iteration:05d}_r{args.replicates}_g{args.games}.json",
                       points[iteration])
            publish()
            print(json.dumps(points[iteration]), flush=True)
            del br, score, rows, opening
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            write_json(out / "progress.json", {"status": "failed",
                       "current_cfr_iteration": iteration,
                       "message": traceback.format_exc()[-3000:]})
            raise
    write_json(out / "progress.json", {"status": "complete", "completed": len(iterations),
               "total": len(iterations), "replicates": args.replicates,
               "games_per_replicate": args.games,
               "message": f"Fresh depth-one scores for {len(iterations)} saved CFR+ snapshots"})


if __name__ == "__main__":
    main()
