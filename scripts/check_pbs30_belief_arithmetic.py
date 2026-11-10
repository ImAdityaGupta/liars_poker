import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import sqlite3
import io
import zlib
import numpy as np
import torch
from scripts.pbs30_runtime import game30, new_model
from scripts.pbs30_batched_eval import EvaluationSearch
from scripts.pbs30_response_service import MeanSearch, IntegratedPopulation
from scripts.pbs18_value_v2 import valid_range


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('high')
    folder = Path('artifacts/pbs30_20261104/response_service_v4')
    with sqlite3.connect(folder/'attacker_p64_seat0.sqlite') as db:
        data = db.execute("SELECT data FROM arrays WHERE kind='opening' AND hid=0").fetchone()[0]
        with np.load(io.BytesIO(zlib.decompress(data))) as f:
            opening = torch.from_numpy(f['a000'])
    d, t, c = game30('cuda')
    net = new_model(d, t, c)
    net.chunk = 65536
    net.load_state_dict(torch.load('artifacts/pbs30_20261104/main/round0061.pt', map_location='cuda', weights_only=False)['model'])
    search = EvaluationSearch(d, t, net, canonical_batch=64)
    tree = search.tree(-1, 0)
    node = tree.masks.index(1)
    off, degree = int(tree.offsets[node]), int(tree.degrees[node])
    edge = off+int((tree.column[off:off+degree] == 9).nonzero()[0])
    root = torch.full((len(opening), 35), 1/35)
    cpu_x, cpu_y = valid_range(root*opening[:, 0]), valid_range(root*opening[:, edge])
    gpu_x = valid_range(root.cuda()*opening[:, 0].cuda())
    gpu_y = valid_range(root.cuda()*opening[:, edge].cuda())
    diff = torch.maximum((cpu_x-gpu_x.cpu()).abs().max(1).values, (cpu_y-gpu_y.cpu()).abs().max(1).values)
    ids = diff.topk(16).indices.cuda()
    mean = MeanSearch(search)
    a = mean.solve(8, cpu_x.cuda()[ids], cpu_y.cuda()[ids], 512, 0)
    b = mean.solve(8, gpu_x[ids], gpu_y[ids], 512, 0)
    result = dict(max_range_difference=float(diff.max()), changed_state_rows=int((diff > 0).sum()),
                  mean_policy_difference_on_16_largest=float((a-b).abs().max()))
    pop = IntegratedPopulation(search, 0, 512, 512, enumerate_opening=True)
    pop.opening = opening
    pop.ensure_states([1 | (1 << 8)])
    sx, sy, _ = pop.states[1 | (1 << 8)]
    result['repaired_range_error'] = float(torch.maximum((sx-gpu_x.cpu()).abs().max(), (sy-gpu_y.cpu()).abs().max()))
    errors = []
    for n in (1, 4, 32, 128):
        for start in (0, 128, 256):
            take = slice(start, start+n)
            updated = valid_range(root[take].cuda()*opening[take, 0].cuda())
            errors.append(float((updated-gpu_x[take]).abs().max()))
    result['gpu_belief_batch_error'] = max(errors)
    assert result['repaired_range_error'] == 0 and result['gpu_belief_batch_error'] == 0
    print(json.dumps(result), flush=True)
    (folder/'belief_arithmetic.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
