import numpy as np
from scripts.showdown_four_meta_core import Columns


def test_parallel_gathers_preserve_saved_half_values_and_order():
    rng=np.random.default_rng(29)
    c=Columns.__new__(Columns)
    # Includes repeated queries, rounding-sensitive half values and signed zero.
    c.arrays=[rng.uniform(-1,1,(203,27)).astype(np.float16) for _ in range(4)]
    c.arrays[0][0,:3]=[0.,-0.,1.]
    p=rng.integers(0,203,70003);q=rng.integers(0,27,len(p))
    p[:3]=0;q[:3]=np.arange(3)
    expected=np.stack([a[p,q].astype(np.float32) for a in c.arrays],1)
    for workers in (1,2,4,16,32):
        c.configure_gather(workers)
        actual=c.gather(p,q)
        np.testing.assert_array_equal(actual.view(np.uint32),expected.view(np.uint32))
    c.close()
    c.values=np.stack(c.arrays,axis=-1)
    for workers in (0,1,8,32):
        c.configure_gather(workers)
        np.testing.assert_array_equal(c.gather(p,q).view(np.uint32),expected.view(np.uint32))
    c.close()
