import gzip
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from scripts.run_cfr_plus_69_sparse_adaptive import load_run, save_snapshot


def main():
    root = Path(sys.argv[1]).resolve()
    command = [sys.executable, '-u', str(ROOT / 'scripts/run_cfr_plus_69_sparse_adaptive.py'),
               '--run-dir', str(root), '--smoke', '--k-start', '5', '--k-end', '5',
               '--action-schedule', '69', '2', '--edge-target', '2000',
               '--snapshot-iterations', '1', '--compressed-checkpoint',
               '--regret-lr-mode', 'fixed', '--regret-fixed-lr', '1e-4',
               '--o4-steps', '2', '--o4-batch', '32', '--max-iterations', '1']
    subprocess.run(command, cwd=ROOT, check=True, timeout=180)
    checkpoint = root / 'latest_checkpoint.pt.gz'
    with gzip.open(checkpoint, 'rb') as source:
        state = torch.load(source, map_location='cpu', weights_only=False)
    sidecar = json.loads((root / 'controller_state.json').read_text())
    if state['experiment_progress']['pending_snapshot'] != '00000001i':
        raise AssertionError('Expected the single heavy checkpoint to precede O4')
    if sidecar['pending_snapshot'] is not None or sidecar['checkpoint_id'] != state['experiment_progress']['checkpoint_id']:
        raise AssertionError('O4 completion was not safely bound to its checkpoint')
    del state
    config = json.loads((root / 'manifest.json').read_text())['settings']
    trainer, progress, replay, fitter, controller = load_run(root, config)
    if progress['pending_snapshot'] is not None or trainer.iteration != 1:
        raise AssertionError('Resume did not reconcile completed snapshot progress')
    before = (root / 'snapshots.jsonl').read_text()
    save_snapshot(trainer, root, progress, config)
    if before != (root / 'snapshots.jsonl').read_text():
        raise AssertionError('Resume duplicated the completed O4 snapshot')
    print('[checkpoint progress smoke passed]', flush=True)


if __name__ == '__main__':
    main()
