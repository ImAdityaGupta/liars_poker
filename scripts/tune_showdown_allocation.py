"""Full-width, fixed-work cold-start sweep for one ordered allocation."""
import argparse
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--batch', type=int)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    if a.batch is None:
        rows = []
        for batch in (256, 512, 1024, 2048, 4096, 8192, 16384):
            path = a.output / f'batch_{batch}.json'
            result = subprocess.run([sys.executable, '-u', __file__, '--config', str(a.config),
                                    '--output', str(a.output), '--batch', str(batch)])
            if result.returncode:
                # Only a diagnosed CUDA OOM may be skipped; correctness errors fail the preflight.
                if path.exists() and json.loads(path.read_text()).get('oom'):
                    break
                raise RuntimeError(f'Batch {batch} failed; inspect the log')
            row = json.loads(path.read_text())
            rows.append(row)
            if batch >= row['roots_per_seat']:
                break  # Larger batch cannot change the number of rows actually processed.
        best = max(rows, key=lambda r: r['edges_per_s'])
        # Avoid choosing an effectively identical larger batch with extra memory pressure.
        chosen = next(r for r in rows if r['edges_per_s'] >= .97 * best['edges_per_s'])
        (a.output / 'selected.json').write_text(json.dumps(dict(batch=chosen['batch'], results=rows), indent=2))
        print('SELECTED ' + json.dumps(chosen), flush=True)
        return
    import torch
    from scripts.run_cfr_plus_69_sparse_adaptive import main as launcher_main
    from liars_poker.training.cfr_plus_69 import experiment_settings, make_trainer
    torch.set_num_threads(2)
    with patch.object(sys, 'argv', ['runner', '--config', str(a.config), '--run-dir', str(a.output / 'unused')]):
        with patch('scripts.run_cfr_plus_69_sparse_adaptive.run') as run:
            launcher_main()
    config = experiment_settings(run.call_args.args[0])
    trainer = make_trainer(config)
    trainer.traversal_inference_rows = 65536
    trainer.action_value_record_reference_batch = config['traversal_batch_size']
    trainer._action_value_records = []
    pilot = trainer.run_iteration(traversals_per_player=(64, 64), traversal_batch_sizes=(64, 64))
    # Cold policies terminate very differently after a few updates. A tiny pilot
    # otherwise chooses only ~100 roots, making every large batch identical.
    roots = max(2048, min(16384, math.ceil(1000000 * 64 / sum(pilot['sampled_claim_edges_by_player']))))
    if config.get('hybrid_prefix_moves'):
        # Do not make the cold sweep exceed the production replay capacity just
        # to reach a nominal batch size. Keep identical useful work across arms.
        per_root=max(pilot['new_regret_records'])/64
        safe_roots=max(1,int(.6*config['regret_buffer_capacity']/max(1,per_root)))
        roots=min(roots,safe_roots)
    rows = []
    try:
        for i in range(7):
            trainer._action_value_records = []
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            row = trainer.run_iteration(traversals_per_player=(roots, roots),
                                       traversal_batch_sizes=(a.batch, a.batch),
                                       q_record_baseline=(512, 512))
            torch.cuda.synchronize()
            assert all(math.isfinite(v) for v in row['regret_loss'] + row['strategy_loss'])
            rows.append(dict(seconds=time.perf_counter()-start,
                             edges=sum(row['sampled_claim_edges_by_player']),
                             peak_GiB=torch.cuda.max_memory_allocated()/2**30))
        measured = rows[2:]
        result = dict(batch=a.batch, roots_per_seat=roots, actual_batch=min(roots, a.batch),
                      median_s=statistics.median(r['seconds'] for r in measured),
                      edges_per_s=sum(r['edges'] for r in measured)/sum(r['seconds'] for r in measured),
                      peak_GiB=max(r['peak_GiB'] for r in rows), records=rows)
    except torch.cuda.OutOfMemoryError:
        (a.output / f'batch_{a.batch}.json').write_text(json.dumps(dict(oom=True, batch=a.batch)))
        raise
    (a.output / f'batch_{a.batch}.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
