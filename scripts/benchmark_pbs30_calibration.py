import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fcntl
import json
import time
import numpy as np
import torch
from scripts.pbs30_runtime import game30, new_model
from scripts.pbs30_batched_eval import EvaluationSearch
from scripts.pbs30_response_service import IntegratedPopulation, IntegratedD1
from scripts.run_pbs30 import atomic_json


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('high')
    out = Path('artifacts/pbs30_20261104/response_service_v3')
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        d, t, c = game30('cuda')
        net = new_model(d, t, c)
        net.chunk = 65536
        net.load_state_dict(torch.load('artifacts/pbs30_20261104/main/round0061.pt', map_location='cuda', weights_only=False)['model'])
        search = EvaluationSearch(d, t, net, leaf_budget=262144)
        root = d.new_full((1, 35), 1/35)
        opening = search.solve(-1, 0, root, root, 512, values=False, trace=True)['trace'].cpu()
        histories = [16, 1024]
        with np.load(out/'exact512_q.npz') as f:
            reference = {h: f[str(h)] for h in histories}
        results = []
        for n, seed in ((16, 91103), (32, 91103), (64, 91103), (32, 311), (32, 715)):
            pop = IntegratedPopulation(search, 0, 512, n, seed)
            pop.opening = opening
            attack = IntegratedD1(pop)
            start = time.perf_counter()
            attack.choices(histories)
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            raw = {h: q.copy() for h, q in attack.q.items()}
            pop.moments = pop.calibrated_moments
            attack.cache.clear()
            attack.q.clear()
            attack.choices(histories)
            for method, qs in (('unbiased', raw), ('calibrated', attack.q)):
                stats = []
                for hid in histories:
                    q, ref = qs[hid], reference[hid]
                    mass = d.cpu().double().numpy()@pop.exact_reach[hid]
                    mass /= mass.sum()
                    legal = np.isfinite(ref)
                    err = np.where(legal, np.nan_to_num(q-ref, nan=0), 0)
                    chosen = q.argmax(1)
                    stats.append(dict(claim=hid.bit_length()-1,
                                      weighted_rmse=float(np.sqrt((err**2*mass[:, None]).sum()/legal[0].sum())),
                                      max_error=float(abs(err).max()),
                                      action_agreement=float(mass@(chosen == ref.argmax(1))),
                                      objective_loss=float(mass@(ref.max(1)-ref[np.arange(35), chosen]))))
                row = dict(method=method, particles=n, seed=seed, seconds=elapsed, stats=stats,
                           gpu_seconds=pop.mean_search.gpu_seconds())
                results.append(row)
                print(json.dumps(row), flush=True)
                atomic_json(out/'calibration.json', results)
            del pop, attack
            search.clear()


if __name__ == '__main__':
    main()
