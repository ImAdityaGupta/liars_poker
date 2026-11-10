import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import torch
from scripts.pbs30_runtime import game30, new_model
from scripts.pbs30_batched_eval import EvaluationSearch
from scripts.pbs30_response_service import MeanSearch


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('high')
    d, t, c = game30('cuda')
    net = new_model(d, t, c)
    net.chunk = 65536
    net.load_state_dict(torch.load('artifacts/pbs30_20261104/main/round0061.pt', map_location='cuda', weights_only=False)['model'])
    search = EvaluationSearch(d, t, net, canonical_batch=64)
    mean = MeanSearch(search)
    torch.manual_seed(331)
    x = torch.rand(4, 35, device='cuda')
    y = torch.rand_like(x)
    x /= x.sum(1, keepdim=True)
    y /= y.sum(1, keepdim=True)
    base = mean.solve(8, x, y, 512, 0)
    results = []
    for n in (1, 4, 32, 128):
        ix = torch.arange(n, device='cuda') % 4
        got = mean.solve(8, x[ix], y[ix], 512, 0)
        error = float((got-base[ix]).abs().max())
        # Actual playing solve can have a different order/multiplicity, but
        # shares the canonical arithmetic shape with the query engine.
        search.solve(8, 0, x[ix], y[ix], 512, values=False, dedup=False)
        engine = search.engines[(8, 0, 64, False)]
        actual = engine.tree.normalize_strategy(engine.avg)[:min(n, 64)]
        actual_error = float((actual[:, mean.edges(8, 0)]-base[ix[:min(n, 64)]]).abs().max())
        row = dict(request_rows=n, mean_error=error, actual_average_error=actual_error)
        results.append(row)
        print(json.dumps(row), flush=True)
        assert error < 1e-6 and actual_error < 2e-6
    out = Path('artifacts/pbs30_20261104/response_service_v4')
    out.mkdir(exist_ok=True)
    (out/'canonical_validation.json').write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
