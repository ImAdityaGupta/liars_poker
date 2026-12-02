"""Full-order parity, including ties and early exits, plus a CPU size probe."""
import json
import time
import numpy as np
from itertools import islice
from scripts.pbs_rank_frontiers import ranked
from scripts.pbs_six_common import OUT,atomic


def main():
    rng=np.random.default_rng(291129)
    for size in (0,1,17,4096,20000):
        for tie in (False,True):
            v=rng.random(size).astype(np.float32)
            if tie:v=(v*7).astype(np.int32).astype(np.float32)
            c=rng.integers(3,2081,size,dtype=np.int16)
            for cap in (2,3,200,10000):
                ids=np.flatnonzero((v>0)&(c<=cap));old=ids[np.argsort(-v[ids],kind='stable')]
                new=np.fromiter(ranked(v,c,cap,chunk=13),dtype=np.int64)
                assert np.array_equal(old,new),(size,tie,cap)
    v=rng.random(8000000).astype(np.float32);c=rng.integers(3,2081,len(v),dtype=np.int16)
    start=time.perf_counter();ids=np.flatnonzero((v>0)&(c<=625000));old=ids[np.argsort(-v[ids],kind='stable')][:20000]
    full=time.perf_counter()-start;start=time.perf_counter()
    new=np.fromiter(islice(ranked(v,c,625000),20000),dtype=np.int64);partial=time.perf_counter()-start
    assert np.array_equal(old,new)
    out=dict(passed=True,leaves=len(v),first=len(new),full_seconds=full,partial_seconds=partial,speedup=full/partial)
    atomic(OUT/'frontier_order_check.json',out);print(json.dumps(out))


if __name__=='__main__':main()
