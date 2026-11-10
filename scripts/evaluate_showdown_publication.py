"""Resumable tensor D1 scoring of one published O4 checkpoint."""
import argparse
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from liars_poker.eval.neural_snapshot_queue import snapshot_jobs, read_scores, evaluate_snapshot, atomic_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--iteration", type=int, required=True)
    p.add_argument("--games", type=int, required=True)
    p.add_argument("--trajectory-batch-size", type=int, default=32768)
    p.add_argument("--inference-rows", type=int, default=65536)
    a = p.parse_args()
    job, = [j for j in snapshot_jobs(a.run_dir) if j["iteration"] == a.iteration]
    output = a.run_dir / "sampled_evaluation"
    output.mkdir(exist_ok=True)
    done = len(read_scores(output / job["snapshot"]))
    while done < a.games:
        if (a.run_dir / "PAUSE").exists():
            return
        atomic_json(output / "queue.json", {"status": "evaluating", "iteration": a.iteration,
                    "games_per_seat": done, "target_games": a.games, "updated_unix": time.time()})
        result = evaluate_snapshot(job, output / job["snapshot"], seed=20261028, depth=1,
                                   games=min(65536, a.games - done), device="cuda", backend="tensor",
                                   trajectory_batch_size=a.trajectory_batch_size, inference_rows=a.inference_rows)
        done = result["games_per_seat"]
        print(f"[eval] iteration={a.iteration} games/seat={done} gap={result['exploitability_estimate']:.6f}", flush=True)
    atomic_json(output / "queue.json", {"status": "complete", "iteration": a.iteration,
                "games_per_seat": done, "updated_unix": time.time()})


if __name__ == "__main__":
    main()
