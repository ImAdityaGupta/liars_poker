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
from scripts.pbs30_response_service import MeanEngine
from scripts.pbs18_core import Tree
from scripts.pbs30_segment_tree import SegmentTree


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
        results = []
        for batch in (32, 128, 512):
            torch.manual_seed(331)
            x = torch.rand(batch, 35, device='cuda')
            y = torch.rand_like(x)
            x /= x.sum(1, keepdim=True)
            y /= y.sum(1, keepdim=True)
            reference = None
            for cls in (Tree, SegmentTree):
                tree = cls(d, t, 8, 0, depth=2)
                engine = MeanEngine(tree, net, batch, 0)
                engine.run(x, y, 4)
                torch.cuda.synchronize()
                start = time.perf_counter()
                out = engine.run(x, y, 512)
                torch.cuda.synchronize()
                elapsed = time.perf_counter()-start
                if reference is None:
                    reference = out
                row = dict(backend=cls.__name__, batch=batch, seconds=elapsed,
                           rows_per_second=batch/elapsed, mean_error=float((out-reference).abs().max()))
                results.append(row)
                print(json.dumps(row), flush=True)
                del engine
        Path('artifacts/pbs30_20261104/response_service_v3/segments.json').write_text(json.dumps(results, indent=2))
        # Fixed inputs placed in different batches: exact iterate integration
        # is only meaningful if batch shape is a harmless scheduling choice.
        for precision in ('high', 'highest'):
            torch.set_float32_matmul_precision(precision)
            torch.manual_seed(331)
            x = torch.rand(4, 35, device='cuda')
            y = torch.rand_like(x)
            x /= x.sum(1, keepdim=True)
            y /= y.sum(1, keepdim=True)
            reference = None
            for batch in (4, 32, 128):
                tree = Tree(d, t, 8, 0, depth=2)
                engine = MeanEngine(tree, net, batch, 0)
                out = engine.run(x, y, 512)
                if reference is None:
                    reference = out
                row = dict(kind='batch_invariance', precision=precision, batch=batch,
                           max_error=float((out-reference).abs().max()))
                results.append(row)
                print(json.dumps(row), flush=True)
                del engine
        Path('artifacts/pbs30_20261104/response_service_v3/segments.json').write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
