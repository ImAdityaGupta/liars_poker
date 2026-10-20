from __future__ import annotations

import argparse
import copy
import gc
import gzip
import json
import math
from pathlib import Path
import signal
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from liars_poker.algo.action_value_baseline import ActionValueFitter
from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser
from scripts.calibrate_cfr69_allocation import ARMS
from scripts.run_cfr_plus_69_sparse_adaptive import make_trainer, install_q
from scripts.run_cfr_plus_18_neural_o4_cpu import atomic_json


def traversal_work(traverser, counts, batch):
    edges = 0
    for seat, count in enumerate(counts):
        for offset in range(0, count, batch):
            result = traverser.run_traversals(seat, min(batch, count - offset))
            edges += result['sampled_claim_edges']
    return edges


def select_batches(rows, arms=ARMS, batches=(128, 256, 512, 1024, 2048), memory_limit=26):
    selected = {}
    for arm in arms:
        candidates = {}
        for batch in batches:
            cases = [row for row in rows if row['arm'] == arm and row['batch'] == batch]
            if {row['workload'] for row in cases} != {'cold_stress', 'late_proxy'}:
                continue
            if any(row['status'] != 'complete' or row['peak_allocated_gib'] > memory_limit for row in cases):
                continue
            candidates[batch] = sum(row['seconds'] for row in cases)
        if not candidates:
            selected[arm] = arms[arm].get('microbatch', 128) if isinstance(arms[arm], dict) else 128
            continue
        fastest = min(candidates.values())
        selected[arm] = min(batch for batch, seconds in candidates.items() if seconds <= fastest * 1.05)
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--budget-seconds', type=float, default=240)
    parser.add_argument('--apply-results', type=Path)
    parser.add_argument('--recipes', type=Path)
    parser.add_argument('--source-arm', default='A2_L1')
    parser.add_argument('--batches', type=int, nargs='+', default=[128, 256, 512, 1024, 2048])
    parser.add_argument('--arms', nargs='+')
    parser.add_argument('--preserve-q-record-density', action='store_true')
    parser.add_argument('--profile-rows', action='store_true')
    parser.add_argument('--allow-small-batches', action='store_true')
    parser.add_argument('--workloads', nargs='+', choices=('cold_stress', 'late_proxy'),
                        default=('cold_stress', 'late_proxy'))
    args = parser.parse_args()
    arms = json.loads(args.recipes.read_text()) if args.recipes else ARMS
    if args.arms:
        arms = {arm: arms[arm] for arm in args.arms}
    if args.apply_results:
        report = json.loads(args.apply_results.read_text())
        if report['status'] != 'complete':
            raise ValueError('Cannot apply unfinished microbatch measurements')
        atomic_json(args.root / 'traversal_batches.json', report['selected'])
        print('[microbatch overrides applied]', flush=True)
        return
    torch.set_num_threads(2)
    source_dir = args.root / args.source_arm
    config = json.loads((source_dir / 'manifest.json').read_text())['settings']
    trainer = make_trainer(config)
    trainer.action_value_record_reference_batch = config['traversal_batch_size']
    initial_weights = [copy.deepcopy(model.state_dict()) for model in trainer.regret_nets]
    args.output.mkdir(parents=True, exist_ok=True)
    scratch = args.output / 'source_checkpoint.pt'
    print('[benchmark] streaming checkpoint decompression', flush=True)
    try:
        with gzip.open(source_dir / 'latest_checkpoint.pt.gz', 'rb') as source, scratch.open('wb') as output:
            shutil.copyfileobj(source, output, length=8 * 1024**2)
        state = torch.load(scratch, map_location='cpu', weights_only=False)
    finally:
        scratch.unlink(missing_ok=True)
    late_weights = [copy.deepcopy(weights) for weights in state['regret_nets']]
    late_iteration = state['iteration']
    q_state = state['action_value_fitter']
    del state
    gc.collect()
    fitter = ActionValueFitter(81, 70, hidden_size=256)
    fitter.load_state_dict(q_state)
    report = {'status': 'running', 'rows': [], 'late_source': args.source_arm,
              'note': 'Cold stress uses 256/1024 roots. Late uses frozen source weights/Q with each schedule, not its own fitted policy. No fits or training-state updates.'}
    trainer.iteration = 1
    trainer._action_value_records = []
    warmup = GPUDeepCFRPlusTraverser(trainer)
    with torch.inference_mode():
        warmup.run_traversals(0, 4)
        warmup.run_traversals(1, 16)
    del warmup
    trainer._action_value_records = None
    torch.cuda.synchronize()
    started = time.perf_counter()

    def timeout(*_):
        raise TimeoutError('Microbatch case exceeded 15 seconds')

    signal.signal(signal.SIGALRM, timeout)
    for workload in args.workloads:
        for model, weights in zip(trainer.regret_nets, initial_weights if workload == 'cold_stress' else late_weights):
            model.load_state_dict(weights)
        trainer.iteration = 1 if workload == 'cold_stress' else late_iteration + 1
        if workload == 'cold_stress':
            trainer.traverser_action_baseline = 'none'
            trainer.action_value_model_path = None
        else:
            install_q(trainer, fitter, args.output)
        for arm, recipe in arms.items():
            schedule = recipe if not args.recipes else recipe.get('schedule')
            summary = args.root / f'{arm if args.recipes else arm + "_L1"}/summary.json'
            progress = json.loads(summary.read_text()) if summary.exists() else {}
            default_counts = (40, 160) if arm.startswith(('N24', 'NP50')) else (100, 400)
            counts = tuple(progress.get('edge_controller', {}).get('last_roots', default_counts))
            if workload == 'cold_stress':
                counts = (64, 256)
            for batch in args.batches:
                if (args.recipes and not args.allow_small_batches
                        and arm.startswith(('N8Ref', 'NFit', 'NLR')) and batch < 128):
                    continue
                if time.perf_counter() - started > args.budget_seconds:
                    break
                for buffer in trainer.regret_buffers:
                    buffer.clear()
                for buffer in trainer.strategy_buffers:
                    buffer.size = buffer.seen = 0
                    buffer.sampler_rng.seed(17)
                trainer._action_value_records = []
                trainer.traverser_action_sample_schedule = tuple(schedule) if schedule else None
                trainer.traverser_action_sample_fraction = recipe.get('fraction') if args.recipes else None
                trainer.traverser_action_min_sample_count = 2 if args.recipes else 1
                trainer.traversal_batch_size = batch
                if args.recipes and args.preserve_q_record_density:
                    baseline_batch = recipe['microbatch']
                    trainer.action_value_record_limit_per_layer = max(
                        128,
                        math.ceil(128 * batch / baseline_batch
                                  / math.ceil(batch / config['traversal_batch_size'])),
                    )
                else:
                    trainer.action_value_record_limit_per_layer = config['q_record_limit_per_layer']
                torch.manual_seed(50317)
                torch.cuda.manual_seed_all(50317)
                traverser = GPUDeepCFRPlusTraverser(trainer)
                row = {'arm': arm, 'workload': workload, 'batch': batch, 'roots': counts,
                       'q_record_limit': trainer.action_value_record_limit_per_layer}
                print(json.dumps({'event': 'case', **row}), flush=True)
                signal.alarm(30 if args.profile_rows else 15)
                before = time.perf_counter()
                try:
                    torch.cuda.reset_peak_memory_stats()
                    with torch.inference_mode():
                        edges = traversal_work(traverser, counts, batch)
                    torch.cuda.synchronize()
                    row.update(status='complete', seconds=time.perf_counter()-before, edges=edges,
                               q_records=sum(records[0].shape[0] for records in trainer._action_value_records),
                               peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,
                               peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3)
                    if args.profile_rows:
                        trainer._action_value_records = None
                        depth_rows = []
                        for seat, count in enumerate(counts):
                            if not count:
                                continue
                            sample = traverser.run_traversals(
                                seat, min(batch, count), profile=True, commit_records=False,
                            )
                            depth_rows.append({
                                'seat': seat,
                                'root_batch': min(batch, count),
                                'peak_rows': sample['peak_rows'],
                                'total_model_rows': sum(
                                    depth['active_rows_in'] for depth in sample['depth_profile']
                                ),
                                'rows_by_depth': [
                                    depth['active_rows_in'] for depth in sample['depth_profile']
                                ],
                                'peak_allocated_gib': sample['peak_allocated_bytes']/1024**3,
                            })
                        row['row_profiles'] = depth_rows
                except (RuntimeError, TimeoutError) as error:
                    row.update(status='failed', error=str(error), seconds=time.perf_counter()-before)
                finally:
                    signal.alarm(0)
                    trainer._action_value_records = None
                    del traverser
                    gc.collect()
                    torch.cuda.empty_cache()
                report['rows'].append(row)
                report['elapsed_s'] = time.perf_counter()-started
                atomic_json(args.output / 'results.json', report)
    report['status'] = 'complete'
    report['selected'] = select_batches(report['rows'], arms=arms, batches=args.batches)
    atomic_json(args.output / 'results.json', report)
    print(json.dumps({'selected': report['selected']}), flush=True)


if __name__ == '__main__':
    main()
