import numpy as np
import pytest
import torch
from scripts.showdown_four_meta_core import Columns,FourCFR,fill_unvisited_prefix,public_histories
from test_showdown_four_meta import game


@pytest.mark.parametrize('seat',[0,1])
def test_selected_leaf_preserves_entire_cfr_update(tmp_path,seat):
    import zstandard as zstd
    import json
    g=game();shape=(len(g.public),len(g.pairs));paths=[]
    rng=np.random.default_rng(10)
    for i in range(3):
        path=tmp_path/str(i);path.mkdir();paths.append(path)
        values=rng.uniform(-1,1,shape).astype(np.float16)
        (path/'manifest.json').write_text(json.dumps(dict(complete=True,shape=list(shape),block_size=5)))
        for lo in range(0,shape[0],5):(path/f'{lo:07d}.zst').write_bytes(zstd.ZstdCompressor().compress(values[lo:lo+5].tobytes()))
    slow=Columns(g,paths,gather_workers=0)
    fast=Columns(g,paths,gather_workers=3,loader_workers=3)
    for a,b in zip(slow.arrays,fast.arrays):np.testing.assert_array_equal(a,b)
    states=[]
    for store,selected in ((slow,False),(fast,True)):
        s=FourCFR(g,store,seat,seed=123);s.selected_leaf_lookup=selected
        for _ in range(3):s.update(64,16,32)
        states.append([*s.regret,*s.average,s.menu,torch.get_rng_state()])
    for a,b in zip(*states):torch.testing.assert_close(a,b,rtol=0,atol=0)
    slow.close();fast.close()


def test_packed_fallback_matches_padded_export():
    from types import SimpleNamespace
    g=game();s=FourCFR(g,SimpleNamespace(options=2),0)
    generator=torch.Generator().manual_seed(21)
    for d,layout in enumerate(s.layouts):
        baseline=torch.rand(layout.entries,generator=generator)
        table=torch.zeros(layout.entries)
        # Both untouched rows and partially populated rows must be preserved.
        table[::11]=torch.rand(len(table[::11]),generator=generator)
        expected=table.clone()
        h=torch.as_tensor(public_histories(g.k,d) if d else np.empty((1,0),np.int16)).long()
        claims=h.repeat_interleave(layout.h,0)
        hands=torch.arange(layout.h).repeat(len(h))
        idx,legal=s.indices(claims,hands)
        untouched=(expected[idx]*legal).sum(1)==0
        take=legal&untouched[:,None]
        expected[idx[take]]=baseline[idx[take]]
        actual=fill_unvisited_prefix(table,baseline,layout)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
