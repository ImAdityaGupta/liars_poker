import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import torch
from scripts.pbs30_runtime import game30, new_model, Engine
from scripts.pbs30_batched_eval import EvaluationSearch
from scripts.pbs30_response_service import MeanEngine
from scripts.pbs18_value_v2 import valid_range


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    d, t, c = game30('cuda')
    net = new_model(d, t, c)
    net.chunk = 65536
    net.load_state_dict(torch.load('artifacts/pbs30_20261104/main/round0061.pt', map_location='cuda', weights_only=False)['model'])
    torch.set_float32_matmul_precision('high')
    search = EvaluationSearch(d, t, net)
    root = d.new_full((1, 35), 1/35)
    opening = search.solve(-1, 0, root, root, 512, values=False, trace=True)['trace']
    tree = search.tree(-1, 0)
    node = tree.masks.index(1)
    off = int(tree.offsets[node])
    ix = off+int((tree.column[off:off+int(tree.degrees[node])] == 9).nonzero()[0])
    x, y = valid_range(opening[:32, 0]/35), valid_range(opening[:32, ix]/35)
    results = []
    for det, precision in ((False, 'high'), (True, 'high'), (True, 'highest')):
        torch.use_deterministic_algorithms(det)
        torch.set_float32_matmul_precision(precision)
        local = search.tree(8, 0)
        base = Engine(local, net, 32, False, True)
        mean = MeanEngine(local, net, 32, 0, True)
        a = base.run(x, y, 512)
        b = base.run(x, y, 512)
        u = mean.run(x, y, 512)
        p = mean.p.clone()
        v = mean.run(x, y, 512)
        deg = int(local.degrees[0])
        row = dict(deterministic=det, precision=precision,
                   base_repeat=float((a['policy']-b['policy']).abs().max()),
                   mean_repeat=float((u-v).abs().max()),
                   final_difference=float((b['sampled_policy']-p).abs().max()),
                   root_mean_difference_supported=float(torch.where(x[:, None]>0, (b['policy'][:, :deg]-u[:, :deg]).abs(), 0).max()))
        results.append(row)
        print(json.dumps(row), flush=True)
        del base, mean
    Path('artifacts/pbs30_20261104/response_service_v2/numerics.json').write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
