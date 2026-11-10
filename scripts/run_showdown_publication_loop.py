"""Train -> publish O4 -> evaluate -> resume, with one GPU owner at a time.

Each stage is a checked subprocess. Training checkpoints before exiting, so
evaluation has the whole GPU available, and a failed evaluation cannot silently
advance the next training segment. Evaluation shards are resumable.
"""
import argparse
import json
import itertools
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from liars_poker.eval.neural_snapshot_queue import atomic_json, snapshot_jobs, read_scores
from scripts.showdown_gap_stop import retire_if_goal_met
from scripts.showdown_publication_schedule import requested_interval


def budget_retune_needed(enabled, edge_target, previous_target):
    """Retune once at each larger mature edge budget, including live overrides."""
    return enabled and edge_target >= 4_000_000 and edge_target > previous_target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--fork-from", type=Path, help="Resume a completed run with changed compute settings")
    parser.add_argument("--traversal-batch-override", type=int)
    parser.add_argument("--continuous", action="store_true", help="Continue publications at the configured cadence until paused")
    parser.add_argument("--retune-after-first", action="store_true", help="Checkpoint-based batch sweep after first publication")
    parser.add_argument("--traversal-inference-rows", type=int, default=0)
    parser.add_argument('--tune-inference',action='store_true')
    parser.add_argument('--retune-at-4m',action='store_true',
                        help='Retune at 4M and subsequent edge-budget increases')
    parser.add_argument("--publication-edges", type=int, default=0,
                        help="After the pending publication, set cadence from intended edges/update")
    parser.add_argument("--boundaries", type=int, nargs="+", default=[250, 500, 1000, 1500, 2000])
    parser.add_argument("--games", type=int, default=1048576)
    parser.add_argument("--final-games", type=int, default=1048576)
    parser.add_argument("--trajectory-batch-size", type=int, default=32768)
    parser.add_argument("--inference-rows", type=int, default=65536)
    args = parser.parse_args()
    if args.boundaries != sorted(set(args.boundaries)) or min(args.boundaries + [args.games, args.final_games]) < 1:
        parser.error("Positive, increasing publication boundaries required")
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text())
    from scripts.showdown_fit_schedule import prepare
    effective=prepare(run,config)
    if effective!=config:
        config=effective
        args.config=run/'fit_recipe_config.json'
        atomic_json(args.config,config)
    tuned_path = run / 'warm_batch_tuning' / 'selected.json'
    if args.retune_after_first and tuned_path.exists():
        args.traversal_batch_override = json.loads(tuned_path.read_text())['batch']
    if (run/'inference_tuning.json').exists():
        args.traversal_inference_rows=json.loads((run/'inference_tuning.json').read_text())['selected']
    cadence, first = config["snapshot_iterations"], config.get("first_snapshot_iteration")
    if any(i != first and i % cadence for i in args.boundaries):
        parser.error("Boundaries must be configured publication iterations")
    def status(stage, boundary, **extra):
        atomic_json(run / "publication_loop.json", {"stage": stage, "boundary": boundary,
                    "updated_unix": time.time(), "continuous": args.continuous, **extra})
    boundary = None
    try:
        if retire_if_goal_met(run):
            status('gap_goal_reached', args.boundaries[0])
            return
        def continuous_boundaries():
            current=args.boundaries[0]
            while True:
                yield current
                current=(current//cadence+1)*cadence
        boundaries = continuous_boundaries() if args.continuous else args.boundaries
        for boundary in boundaries:
            if (run / "PAUSE").exists():
                status("paused", boundary)
                return
            summary = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else {}
            if summary.get("iteration", 0) < boundary or summary.get('pending_snapshot'):
                status("training_and_o4", boundary)
                command = [sys.executable, "-u", "scripts/run_cfr_plus_69_sparse_adaptive.py",
                                "--run-dir", str(run), "--config", str(args.config.resolve()),
                                "--max-iterations", str(boundary),
                                "--traversal-inference-rows", str(args.traversal_inference_rows)]
                if args.fork_from is not None:
                    command.extend(["--fork-from", str(args.fork_from.resolve())])
                if args.traversal_batch_override is not None:
                    command.extend(["--traversal-batch-override", str(args.traversal_batch_override)])
                subprocess.run(command, cwd=ROOT, check=True)
            if (run / "PAUSE").exists():
                status("paused", boundary)
                return
            jobs = [j for j in snapshot_jobs(run) if j["iteration"] == boundary]
            if len(jobs) != 1:
                raise RuntimeError(f"Expected exactly one O4 publication at {boundary}")
            target = args.final_games if not args.continuous and boundary == args.boundaries[-1] else args.games
            request=run/'evaluation_games.json'
            if request.exists():
                target=json.loads(request.read_text())['games_per_seat']
                if type(target) is not int or target<1:raise ValueError('Evaluation games must be a positive integer')
            status("evaluating", boundary, games_per_seat=target)
            # Specific publication only: the final higher sample target must
            # not accidentally rescore every earlier checkpoint to 524,288.
            subprocess.run([sys.executable, "-u", "scripts/evaluate_showdown_publication.py",
                            "--run-dir", str(run), "--iteration", str(boundary), "--games", str(target),
                            "--trajectory-batch-size", str(args.trajectory_batch_size),
                            "--inference-rows", str(args.inference_rows)], cwd=ROOT, check=True)
            if (run / "PAUSE").exists():
                status("paused", boundary)
                return
            published=json.loads((run/'summary.json').read_text())
            if (run/'storage_policy.json').exists() or (run.parent/'storage_policy.json').exists():
                from scripts.showdown_retention import retain_neural
                retain_neural(run)
            if retire_if_goal_met(run, boundary):
                status('gap_goal_reached', boundary)
                return
            edge_target=published.get('edge_controller',{}).get('target_edges',0)
            previous_tuning=json.loads(tuned_path.read_text()) if tuned_path.exists() else {}
            retune=budget_retune_needed(args.retune_at_4m, edge_target, previous_tuning.get('edge_target',0))
            budget_tag=f'{edge_target // 1000000}m' if edge_target % 1000000 == 0 else str(edge_target)
            if args.retune_after_first and (not tuned_path.exists() or retune):
                status('tuning_warm_batches', boundary)
                tuning_dir=run/(f'warm_batch_tuning_{budget_tag}' if retune else 'warm_batch_tuning')
                latest=json.loads((run/'training.jsonl').read_text().splitlines()[-1])
                tuning_roots=latest['roots_by_player']
                subprocess.run([sys.executable, '-u', 'scripts/benchmark_showdown_checkpoint_batches.py',
                                '--source', str(run), '--output', str(tuning_dir),
                                '--roots', str(tuning_roots[0]), '--roots-p2', str(tuning_roots[1]), '--updates', '9'], cwd=ROOT, check=True)
                rows = [json.loads(path.read_text())['summary'] for path in tuning_dir.glob('result_*.json')]
                best = max(row['edges_per_s'] for row in rows)
                chosen = min((row for row in rows if row['edges_per_s'] >= .97 * best), key=lambda row: row['batch'])
                args.traversal_batch_override = chosen['batch']
                if args.tune_inference:
                    status('tuning_regret_inference',boundary)
                    inference_dir=run/(f'inference_tuning_{budget_tag}' if retune else 'inference_tuning_first')
                    subprocess.run([sys.executable,'-u','scripts/sweep_showdown_inference.py',
                                    '--source',str(run),'--output',str(inference_dir),'--repetitions','3',
                                    '--batch',str(chosen['batch'])],cwd=ROOT,check=True)
                    result=json.loads((inference_dir/'result.json').read_text())
                    atomic_json(run/'inference_tuning.json',result)
                    args.traversal_inference_rows=result['selected']
                atomic_json(tuned_path, dict(batch=chosen['batch'], results=rows,edge_target=edge_target))
            if args.publication_edges:
                summary = json.loads((run / 'summary.json').read_text())
                target = summary['edge_controller']['target_edges']
                if args.publication_edges % target:
                    raise ValueError('Publication edges must be a multiple of update edges')
                cadence = args.publication_edges // target
                config = {**config, 'snapshot_iterations': cadence, 'first_snapshot_iteration': 0}
                args.config = run / 'publication_config.json'
                atomic_json(args.config, config)
            requested = requested_interval(run, cadence)
            if requested != cadence:
                cadence = requested
                config = {**config, 'snapshot_iterations': cadence, 'first_snapshot_iteration': 0}
                args.config = run/'publication_config.json'
                atomic_json(args.config, config)
        status("complete", boundary)
    except BaseException as error:
        status("error", boundary, error=str(error))
        raise


if __name__ == "__main__":
    main()
