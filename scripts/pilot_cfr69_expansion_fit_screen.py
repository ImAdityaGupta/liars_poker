from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from scripts.run_cfr_plus_69_sparse_adaptive import make_trainer, load_run, save_checkpoint, save_snapshot
from scripts.run_cfr_plus_18_neural_o4_cpu import atomic_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--recipes', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    recipes = json.loads(args.recipes.read_text())
    report = {'status': 'running', 'rows': [], 'arms': recipes}
    args.root.mkdir(parents=True, exist_ok=True)
    base = {
        'seed': 17, 'regret_batch_size': 4096, 'regret_train_steps': 24,
        'strategy_train_steps': 6, 'regret_buffer_capacity': 8_000_000,
        'strategy_buffer_capacity': 8_000_000, 'traversal_batch_size': 1,
        'action_schedule': [69, 8, 8], 'q_record_limit_per_layer': 128,
        'snapshot_minutes': 30, 'checkpoint_minutes': 60, 'q_fit_minutes': 5,
        'o4_steps': 2, 'o4_batch': 32, 'compressed_checkpoint': True,
        'snapshot_iterations': 500, 'regret_lr_mode': 'fixed', 'regret_fixed_lr': .0003,
    }
    for arm, recipe in recipes.items():
        config = {**base, 'regret_train_steps': recipe['steps'], 'regret_fixed_lr': recipe['lr'],
                  'action_schedule': recipe.get('schedule'), 'action_fraction': recipe.get('fraction'), 'action_min_claims': 2}
        started = time.perf_counter()
        trainer = make_trainer(config)
        for optimizer in trainer.regret_optimizers:
            for group in optimizer.param_groups:
                group['lr'] = recipe['lr']
        torch.cuda.reset_peak_memory_stats()
        trainer._action_value_records = []
        stats = trainer.run_iteration(traversals_per_player=(1, 4))
        torch.cuda.synchronize()
        if not all(torch.isfinite(parameter).all() for model in trainer.regret_nets for parameter in model.parameters()):
            raise RuntimeError(f'Nonfinite weights in {arm}')
        edges = stats['action_sampling']['sampled_claim_edges']
        row = {'arm': arm, 'status': 'complete', 'roots_total': 5, 'edges': edges,
               'edges_per_root': edges / 5, 'seconds': time.perf_counter() - started,
               'peak_allocated_gib': torch.cuda.max_memory_allocated() / 1024**3}
        report['rows'].append(row)
        atomic_json(args.root / 'calibration.json', report)
        print(json.dumps(row), flush=True)
        del trainer, stats
        gc.collect()
        torch.cuda.empty_cache()
    config = {**base, 'action_schedule': None, 'action_fraction': .25, 'action_min_claims': 2}
    run = args.root / 'resume_smoke'
    run.mkdir(exist_ok=True)
    trainer, progress, replay, fitter, controller = load_run(run, config)
    trainer._action_value_records = []
    trainer.run_iteration(traversals_per_player=(1, 4))
    progress.update(iteration=trainer.iteration, pending_snapshot='00000001i')
    save_checkpoint(trainer, run, progress, replay, fitter, controller)
    before = [parameter.detach().cpu().clone() for model in trainer.strategy_nets for parameter in model.parameters()]
    save_snapshot(trainer, run, progress, config)
    for initial, current in zip(before, (parameter for model in trainer.strategy_nets for parameter in model.parameters())):
        torch.testing.assert_close(initial, current.cpu(), rtol=0, atol=0)
    del trainer, replay, fitter, controller
    gc.collect()
    torch.cuda.empty_cache()
    trainer, progress, replay, fitter, controller = load_run(run, config)
    assert trainer.traverser_action_sample_fraction == .25
    assert trainer.traverser_action_min_sample_count == 2
    assert trainer.iteration == 1
    report.update(status='complete', fraction_checkpoint_resume=True, o4_did_not_modify_online=True)
    atomic_json(args.root / 'calibration.json', report)


if __name__ == '__main__':
    main()
