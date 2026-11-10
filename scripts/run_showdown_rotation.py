"""Single-GPU, resumable round-robin training with bounded wall-clock visits."""
import argparse
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from liars_poker.eval.neural_snapshot_queue import atomic_json

ALLOCATIONS = ('2v3', '3v2', '2v4', '4v2', '3v3')
ALL_RUNS = (*ALLOCATIONS, '2v3-hybrid', '2v4-hybrid', '4v2-hybrid', '3v3-hybrid', '3v4-hybrid', '4v3-hybrid', '2v5-hybrid', '5v2-hybrid', '3v5-hybrid', '5v3-hybrid', '4v4-hybrid', '5v4-hybrid', '4v5-hybrid', '5v5-hybrid')


ALL_RUNS += ('4v5-control', '4v5-lower-lr', '4v5-more-regret')


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def active_allocations(root):
    names = tuple(read(root / 'active_allocations.json').get('allocations', ALLOCATIONS))
    if not names or len(set(names)) != len(names) or any(n not in ALL_RUNS for n in names):
        raise ValueError('Invalid active allocation list')
    return tuple(n for n in names if not (root/n/'stopped_at_gap_goal.json').exists())


def next_active_index(previous, current, active):
    if not active:
        return 0
    for offset in range(1, len(previous) + 1):
        candidate = previous[(previous.index(current) + offset) % len(previous)]
        if candidate in active:
            return active.index(candidate)
    return 0


def next_boundary(run, cadence=500):
    # A paused publication can still need its O4 fit or remaining evaluation shards.
    previous = read(run / 'publication_loop.json').get('boundary')
    if previous is not None:
        return previous
    cadence = read(run / 'manifest.json').get('settings', {}).get('snapshot_iterations', cadence)
    iteration = read(run / 'summary.json').get('iteration', 0)
    return max(cadence, ((iteration + cadence - 1) // cadence) * cadence)


def remaining_visit_seconds(state, budget):
    if state.get('stage') == 'paused' and state.get('visit_deadline_unix'):
        return max(0, min(budget, state['visit_deadline_unix'] - state['updated_unix']))
    return budget


def visit_recipe(config, visit):
    """Two full queue cycles at 2M, then 4M; publications every 2B edges."""
    result = dict(config)
    if config.get('hybrid_prefix_moves'):
        return result, None  # Fresh hybrid uses its own iteration ramp, not queue age.
    promoted = visit >= 2 * len(ALLOCATIONS)
    result['snapshot_iterations'] = 500 if promoted else 1000
    return result, (4000000 if promoted else None)


def preflight(root, name, config):
    smoke=root/('hybrid_smoke' if name=='2v3-hybrid' else 'smoke_'+name)
    if read(config).get('hybrid_prefix_moves') and not (smoke/'passed.json').exists():
        subprocess.run([sys.executable, '-u', 'scripts/check_showdown_hybrid.py',
                        '--config',str(config),'--name',name,'--output', str(smoke)], cwd=ROOT, check=True)
    tuning = root / ('tuning_' + name)
    if not (tuning / 'selected.json').exists():
        subprocess.run([sys.executable, '-u', 'scripts/tune_showdown_allocation.py',
                        '--config', str(config), '--output', str(tuning)], cwd=ROOT, check=True)
    evaluation = root / ('evaluation_' + name + '.json')
    if not evaluation.exists():
        subprocess.run([sys.executable, '-u', 'scripts/benchmark_showdown_2v2.py',
                                '--hands', *name.split('-')[0].split('v'), '--reference-games', '16', '--games', '8192',
                        '--rows', '16384', '65536', '--batches', '2048', '8192',
                        '--output', str(evaluation)], cwd=ROOT, check=True)
    scores = read(evaluation)
    assert scores['correctness_max_score_error'] < 2e-6
    best = max(scores['sweep'], key=lambda r: r['games_both_seats_per_s'])
    return read(tuning / 'selected.json')['batch'], best


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--visit-minutes', type=float, default=75)
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--one-visit', action='store_true', help='Yield after one complete visit to an outer GPU scheduler')
    a = p.parse_args()
    if a.visit_minutes <= 0:
        p.error('Visit duration must be positive')
    root = a.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    # Linux VM only; the lock is released automatically even after a crash.
    import fcntl
    lock = (root / 'owner.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = read(root / 'rotation.json')
    allocations = active_allocations(root)
    index = state.get('next_index', 0) % max(1, len(allocations))
    if state.get('stage') == 'paused' and state.get('allocation') in allocations:
        index = allocations.index(state['allocation'])
    visit = state.get('visit', 0)
    resumed_budget = remaining_visit_seconds(state, 60*a.visit_minutes)
    stopped = [False]
    def stop(*_):
        stopped[0] = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    def status(stage, **extra):
        state.update(stage=stage, next_index=index, visit=visit, updated_unix=time.time(), **extra)
        atomic_json(root / 'rotation.json', state)
    failures = 0
    while not stopped[0] and not (root / 'PAUSE').exists():
        if not allocations:
            status('all_gap_goals_reached', allocation=None)
            return
        name = allocations[index]
        run = root / name
        run.mkdir(exist_ok=True)
        config = ROOT / 'configs' / 'neural_cfr_plus' / f'showdown_rank6_{name}.json'
        if shutil.disk_usage(root).free < 15 * 2**30:
            status('disk_space_required', allocation=name)
            return
        try:
            status('preflight', allocation=name, error=None, visit_started_unix=None)
            batch, evaluation = preflight(root, name, config)
            if a.preflight_only:
                index += 1
                if index == len(allocations):
                    index = 0
                    status('preflight_complete')
                    return
                continue
            if stopped[0] or (root / 'PAUSE').exists():
                break
            # Only this queue owns these run directories. Global PAUSE is never removed.
            (run / 'PAUSE').unlink(missing_ok=True)
            effective, override = visit_recipe(read(config), visit)
            desired_interval = read(run/'publication_interval.json').get('iterations',effective['snapshot_iterations'])
            # Finish the saved boundary with its existing publication schedule.
            saved_settings = read(run / 'manifest.json').get('settings')
            if saved_settings:
                effective['snapshot_iterations'] = saved_settings['snapshot_iterations']
            effective_path = run / 'queue_config.json'
            atomic_json(effective_path, effective)
            if override is not None:
                atomic_json(run / 'edge_target.json', dict(edge_target=override,
                            reason='third queue visit onward', queue_visit=visit))
            config = effective_path
            boundary = next_boundary(run)
            inference_rows = read(run / 'inference_tuning.json').get('selected', 65536)
            batch = read(run / 'warm_batch_tuning' / 'selected.json').get('batch', batch)
            start = time.time()
            deadline = start + resumed_budget
            resumed_budget = 60*a.visit_minutes
            status('running', allocation=name, visit_started_unix=start,
                   visit_deadline_unix=deadline, traversal_batch=batch,
                   traversal_inference_rows=inference_rows, evaluation_settings=evaluation,
                   intended_edges_per_update=override or read(run/'edge_target.json').get('edge_target') or read(root/'edge_target.json').get('edge_target') or read(run/'summary.json').get('edge_controller',{}).get('target_edges',effective['edge_target']),
                   publication_interval=desired_interval)
            command = [sys.executable, '-u', 'scripts/run_showdown_publication_loop.py',
                       '--run-dir', str(run), '--config', str(config), '--continuous',
                       '--retune-after-first', '--traversal-inference-rows', str(inference_rows),
                       '--publication-edges', '0' if effective.get('hybrid_prefix_moves') else '2000000000',
                       '--boundaries', str(boundary), '--traversal-batch-override', str(batch),
                       '--trajectory-batch-size', str(evaluation['trajectory_batch']),
                       '--inference-rows', str(evaluation['inference_rows'])]
            if read(root/'efficiency.json').get('tune_inference'):
                command.extend(['--tune-inference','--retune-at-4m'])
            with (run / 'train.log').open('a', buffering=1) as log:
                child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                try:
                    while child.poll() is None:
                        if time.time() >= deadline or stopped[0] or (root / 'PAUSE').exists():
                            (run / 'PAUSE').touch()
                            status('checkpointing', allocation=name)
                        time.sleep(5)
                    if child.returncode:
                        raise RuntimeError(f'{name} publication loop exited {child.returncode}; see {run}/train.log')
                finally:
                    if child.poll() is None:
                        (run / 'PAUSE').touch()
                        child.wait()  # Never start another GPU owner until checkpointing finishes.
            with (root / 'visits.jsonl').open('a') as out:
                out.write(json.dumps(dict(allocation=name, visit=visit, start=start,
                                          end=time.time(), summary=read(run/'summary.json'))) + '\n')
            failures = 0
        except Exception as error:
            failures += 1
            status('allocation_error', error=str(error), allocation=name)
            print(str(error), flush=True)
            with (root / 'errors.jsonl').open('a') as out:
                out.write(json.dumps(dict(time=time.time(), allocation=name, error=str(error))) + '\n')
            if failures >= len(allocations):
                status('all_allocations_failed')
                raise
        if stopped[0] or (root / 'PAUSE').exists():
            break  # Resume this same allocation after an explicit overall pause.
        active = active_allocations(root)
        index = next_active_index(allocations, name, active)
        allocations = active
        visit += 1
        status('rotating')
        if a.one_visit:
            status('visit_complete')
            return
    status('paused')


if __name__ == '__main__':
    main()
