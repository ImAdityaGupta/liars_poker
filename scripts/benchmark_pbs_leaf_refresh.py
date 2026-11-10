"""Finite CUDA correctness gates and timings on the actual 246-hand game."""
import gc
import statistics
import time
import torch
from scripts.pbs18_core import normalize
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_two_action import TwoActionEngine
from scripts.pbs_leaf_refresh import RefreshEngine


@torch.no_grad()
def benchmark(d, t, net, log):
    checks = []
    for actor in (0, 1):
        tree = SharedMassTree(d, t, 35, actor, depth=2)
        x, y = normalize(torch.rand(2, len(d), device=d.device)), normalize(torch.rand(2, len(d), device=d.device))
        draws = torch.tensor([3, 13], device=d.device)
        old = TwoActionEngine(tree, net, 2, values=False)
        expected = old.run(x, y, 16, draws, trace=True)
        new = RefreshEngine(tree, net, 2, values=False, refresh=1)
        actual = new.run(x, y, 16, draws, trace=True)
        torch.testing.assert_close(actual['trace'], expected['trace'], rtol=0, atol=0)
        torch.testing.assert_close(actual['sampled_policy'], expected['sampled_policy'], rtol=0, atol=0)
        del old, new, expected, actual
        for refresh in (4, 8):
            new = RefreshEngine(tree, net, 2, values=False, refresh=refresh)
            eager = RefreshEngine(tree, net, 2, values=False, refresh=refresh, graph=False)
            a = new.run(x, y, 16, draws, trace=True)
            b = eager.run(x, y, 16, draws, trace=True)
            torch.testing.assert_close(a['trace'], b['trace'], rtol=0, atol=0)
            torch.testing.assert_close(a['sampled_policy'], b['sampled_policy'], rtol=0, atol=0)
            repeat = new.run(x, y, 16, draws, trace=True)
            torch.testing.assert_close(a['trace'], repeat['trace'], rtol=0, atol=0)
            checks.append(dict(actor=actor, refresh=refresh, bitwise_graph_eager_and_reset=True))
            del new, eager, a, b, repeat
        del tree
        gc.collect(); torch.cuda.empty_cache()
    log(kind='refresh_gpu_correctness_passed', checks=checks)
    rows = []
    for last, batch in ((-1, 1), (8, 8), (35, 8), (55, 8)):
        tree = SharedMassTree(d, t, last, 0, depth=2)
        # Varying, sparse beliefs rather than only uniform roots.
        x = torch.rand(batch, len(d), device=d.device).pow(4)
        y = torch.rand_like(x).pow(4)
        x[:, ::7] = 0; y[:, ::9] = 0
        x, y = normalize(x), normalize(y)
        for refresh in (1, 4, 8):
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            e = TwoActionEngine(tree, net, batch, values=False) if refresh == 1 else RefreshEngine(tree, net, batch, values=False, refresh=refresh)
            e.run(x, y, 16); torch.cuda.synchronize()
            setup = time.perf_counter()-start
            samples = []
            for _ in range(3):
                start = time.perf_counter(); e.run(x, y, 256); torch.cuda.synchronize()
                samples.append(time.perf_counter()-start)
            r = dict(last=last, batch=batch, refresh=refresh, updates=256,
                     seconds=statistics.median(samples), repeats=samples, setup_seconds=setup,
                     peak_gib=torch.cuda.max_memory_allocated()/2**30)
            rows.append(r); log(kind='refresh_benchmark', **r)
            del e; gc.collect(); torch.cuda.empty_cache()
        del tree
    return dict(checks=checks, timings=rows)
