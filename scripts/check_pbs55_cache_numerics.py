"""Follow-up: rounding error versus reach-weighted CFR policy differences."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys, json, time, fcntl
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from scripts.run_pbs55_speed import measure, inputs, clean
from scripts.pbs55_runtime import game55, new_model, TargetEngine
from scripts.pbs18_core import Tree
from scripts.pbs_value_speed import FactoredLeafCache
from scripts.run_pbs30 import atomic_json


@torch.no_grad()
def main():
    out = Path('artifacts/pbs55_speed_20261107')
    source = Path('artifacts/pbs55_20261105/main')
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
        summary = json.loads((out/'summary.json').read_text()); rnd = summary['source_round']
        data = torch.load(source/f'targets{rnd:04d}.pt', weights_only=True)
        d, t, c = game55('cuda'); net = new_model(d, t, c); net.chunk = 32768
        net.load_state_dict(torch.load(source/f'round{rnd:04d}.pt', weights_only=True, map_location='cpu')['model'])
        results = []
        def log(**kw):
            event = dict(**kw, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
            print(json.dumps(event), flush=True)
            atomic_json(out/'numerics.json', dict(status=event, results=results))
            summary['cache_numerics'] = results
            atomic_json(source/'speed_experiment.json', dict(status=event, summary=summary))
        for precision in ('high', 'highest'):
            torch.set_float32_matmul_precision(precision)
            log(kind='cache_numerical_check', precision=precision)
            tree = Tree(d, t, 8, 0, depth=2); x, y = inputs(data, 8, 0, 8, d.device)
            engine = TargetEngine(tree, net, 8, True, True); engine.run(x, y, 32)
            reach = tree.reaches(engine.p, x, y); cache = FactoredLeafCache(tree, net, 8)
            for s in (0, 1): cache.update(reach, s)
            ids = tree.boundary
            ref = net(tree.lasts[ids].expand(8, -1).reshape(-1),
                      reach[0][:, ids].reshape(-1, 246), reach[1][:, ids].reshape(-1, 246), 0)
            got = cache.predictions()
            error = torch.cat([(a-b.reshape_as(a)).flatten() for a, b in zip(ref, got)])
            onepass = dict(rmse=float(error.square().mean().sqrt()), max_error=float(error.abs().max()))
            del tree, engine, reach, cache, ref, got, error; clean()
            baseline, ref = measure(net, data, 8, 0, 8, False, 512)
            cached, got = measure(net, data, 8, 0, 8, True, 512)
            m = tuple(v.cpu() for v in net.marginals(x, y))
            policy_tv = (ref['policy']-got['policy']).abs().sum(1)/2
            row = dict(precision=precision, one_forward=onepass,
                baseline_seconds=baseline['seconds'], cached_seconds=cached['seconds'],
                speedup=baseline['seconds']/cached['seconds'],
                mean_policy_tv=float(policy_tv.mean()),
                reachable_policy_tv=float((policy_tv*m[0]).sum(1).mean()),
                reachable_target_rmse=float((sum(((ref['values'][s]-got['values'][s]).square()*m[s]).sum(1).mean()
                                                  for s in (0, 1))/2).sqrt()))
            results.append(row); log(kind='cache_numerical_result', **row)
        atomic_json(out/'summary.json', summary)
        log(kind='screen_complete_main_training_paused')


if __name__ == '__main__': main()
