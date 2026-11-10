import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fcntl
import json
import time
import torch
from scripts.pbs30_runtime import game30, new_model
from scripts.pbs30_batched_eval import EvaluationSearch
from scripts.pbs30_response_service import MeanSearch


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('high')
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        d, t, c = game30('cuda')
        net = new_model(d, t, c)
        net.chunk = 65536
        net.load_state_dict(torch.load('artifacts/pbs30_20261104/main/round0061.pt', map_location='cuda', weights_only=False)['model'])
        search = EvaluationSearch(d, t, net, canonical_batch=64)
        torch.manual_seed(331)
        x = torch.rand(512, 35, device='cuda')
        y = torch.rand_like(x)
        x /= x.sum(1, keepdim=True)
        y /= y.sum(1, keepdim=True)
        rows, reference = [], None
        for count in (1, 2, 4, 8):
            query = MeanSearch(search, streams=count)
            query.solve(8, x, y, 4, 0)
            torch.cuda.synchronize()
            start = time.perf_counter()
            got = query.solve(8, x, y, 512, 0)
            torch.cuda.synchronize()
            seconds = time.perf_counter()-start
            if reference is None:
                reference = got
            error = float((got-reference).abs().max())
            row = dict(streams=count, seconds=seconds, rows_per_second=len(x)/seconds, max_error=error)
            rows.append(row)
            print(json.dumps(row), flush=True)
            Path('artifacts/pbs30_20261104/response_service_v4/streams.json').write_text(json.dumps(rows, indent=2))
            if error != 0:
                raise RuntimeError(f'Concurrent numerical mismatch: {row}')
            del query
            torch.cuda.empty_cache()
        Path('artifacts/pbs30_20261104/response_service_v4/streams.json').write_text(json.dumps(rows, indent=2))


if __name__ == '__main__':
    main()
