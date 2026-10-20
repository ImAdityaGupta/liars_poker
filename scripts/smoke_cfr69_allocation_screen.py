from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from scripts.queue_cfr69_allocation_screen import ARMS, child_command
from scripts.run_cfr_plus_69_sparse_adaptive import load_run, save_snapshot
from scripts.run_cfr_plus_18_neural_o4_cpu import atomic_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--real-recipe', action='store_true')
    parser.add_argument('--arms', nargs='+', choices=ARMS)
    args = parser.parse_args()
    completed = []
    for arm in args.arms or ARMS:
        command = child_command(args.root, arm, 2, 50 if args.real_recipe else 5,
                                200000 if args.real_recipe else 20000, smoke=not args.real_recipe)
        if args.real_recipe:
            command.extend(['--o4-steps', '2', '--o4-batch', '32'])
        subprocess.run(command, cwd=ROOT, check=True, timeout=180)
        path = args.root / arm
        config = json.loads((path / 'manifest.json').read_text())['settings']
        trainer, progress, replay, fitter, controller = load_run(path, config)
        if trainer.iteration != 2:
            raise AssertionError('Lossless checkpoint did not resume the completed iteration')
        if arm in ('A2_L1', 'C30_L3'):
            before = [parameter.detach().clone() for model in trainer.strategy_nets for parameter in model.parameters()]
            progress['pending_snapshot'] = '00000002i'
            save_snapshot(trainer, path, progress, config)
            after = [parameter for model in trainer.strategy_nets for parameter in model.parameters()]
            for initial, current in zip(before, after):
                torch.testing.assert_close(initial, current, rtol=0, atol=0)
            if not (path / 'snapshots/00000002i/READY.json').exists():
                raise AssertionError('O4 did not publish a policy')
        del trainer, progress, replay, fitter, controller
        torch.cuda.empty_cache()
        completed.append(arm)
        atomic_json(args.root / 'smoke_status.json', {'status': 'running', 'completed': completed})
        print(f'[smoke passed] {arm}', flush=True)
    atomic_json(args.root / 'smoke_status.json', {'status': 'complete', 'completed': completed})


if __name__ == '__main__':
    main()
