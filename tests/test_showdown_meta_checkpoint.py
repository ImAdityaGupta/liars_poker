import json
import pytest
import torch
from scripts.showdown_meta_checkpoint import save_compressed,load_checkpoint


def test_compressed_state_exact_roundtrip_and_truncation(tmp_path):
    pytest.importorskip('zstandard')
    state=dict(iteration=1713,regret=[torch.rand(100,7),torch.zeros(1024,32)],
               average=[torch.randn(50)],menu=torch.arange(173).float(),
               rng=torch.get_rng_state(),cuda_rng=None)
    p=tmp_path/'checkpoint.pt.zst'
    result=save_compressed(state,p)
    actual=load_checkpoint(p)
    assert result['verified'] and actual['iteration']==state['iteration']
    for key in ('regret','average'):
        for a,b in zip(actual[key],state[key]):torch.testing.assert_close(a,b,rtol=0,atol=0)
    for key in ('menu','rng'):assert torch.equal(actual[key],state[key])
    assert result['compressed_bytes']<result['uncompressed_bytes']
    save_compressed({**state,'iteration':1714},p)
    assert load_checkpoint(p)['iteration']==1714
    assert load_checkpoint(p.with_name(p.name+'.previous'))['iteration']==1713
    # Corruption must not silently turn into a valid resumable checkpoint.
    raw=bytearray(p.read_bytes());raw[len(raw)//2]^=127;p.write_bytes(raw)
    with pytest.raises(Exception):load_checkpoint(p)
