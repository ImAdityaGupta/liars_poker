"""Check and time compact inference without repeated marginals/terminal work."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys, json, time, fcntl
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from scripts.run_pbs55_speed import measure, components
from scripts.pbs55_runtime import game55, TrainingSearch
from scripts.pbs_value_speed import CompactValue, CompactTargetEngine
from scripts.pbs_claim_order_collection import collect
from scripts.run_pbs30 import atomic_json, save


def main():
    out = Path('artifacts/pbs55_speed_20261107'); source = Path('artifacts/pbs55_20261105/main')
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision('high'); torch.manual_seed(570119)
        summary = json.loads((out/'summary.json').read_text()); rnd = summary['source_round']
        data = torch.load(source/f'targets{rnd:04d}.pt', weights_only=True)
        d, t, c = game55('cuda'); net = CompactValue(d, t, c).to(d.device).eval()
        net.load_state_dict(torch.load(out/'compact616.pt', map_location='cpu', weights_only=True)['model'])
        results = []
        def log(**kw):
            event = dict(**kw, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
            print(json.dumps(event), flush=True)
            summary['compact_boundary'] = results
            atomic_json(out/'summary.json', summary)
            atomic_json(source/'speed_experiment.json', dict(status=event, summary=summary))
        log(kind='compact_boundary_profile')
        summary['compact_components'] = components(net, data)
        for last, actor in [(8, 0), (32, 0), (56, 0), (32, 1)]:
            baseline, ref = measure(net, data, last, actor, 8, False, 512)
            fast, got = measure(net, data, last, actor, 8, False, 512, CompactTargetEngine)
            for a, b in zip(ref['values']+[ref['policy']], got['values']+[got['policy']]):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            item = dict(last=last, actor=actor, batch=8, baseline=baseline, optimized=fast, bitwise=True,
                        speedup=baseline['seconds']/fast['seconds'])
            results.append(item); log(kind='compact_boundary_result', **item)
        for batch in (16, 32, 64):
            for last in (8, 32, 56):
                fast, _ = measure(net, data, last, 0, batch, False, 64, CompactTargetEngine)
                fast['model'] = 'compact_boundary'
                summary['benchmarks'].append(fast); log(kind='batch_result', **fast)
        # A real collection pass checks the whole integration and samples fresh
        # search targets. This is a screen, not a replacement training round.
        class FastCompactSearch(TrainingSearch): engine_class = CompactTargetEngine
        search = FastCompactSearch(d, t, net, canonical_batch=8)
        log(kind='compact_collection_start', episodes=128, updates=512, batch=8)
        fresh, stats = collect(search, 128, 512, log)
        search.clear(); save(out/'compact_collection.pt', fresh)
        summary['compact_collection'] = stats
        log(kind='screen_complete_main_training_paused', compact_collection=stats)


if __name__ == '__main__': main()
