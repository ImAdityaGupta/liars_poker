"""Verify compressed replacement of the current checkpoint before migration."""
import sys,json,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.showdown_meta_checkpoint import save_compressed,load_checkpoint
root=ROOT/'artifacts/showdown_2v5_meta_20261031'
torch.set_num_threads(1)
old=root/'solves/p1_02/checkpoint.pt';new=old.with_suffix('.pt.zst')
if old.exists():
    state=load_checkpoint(old);result=save_compressed(state,new)
    restored=load_checkpoint(new)
    assert restored.keys()==state.keys()
    for k,v in state.items():
        w=restored[k]
        if isinstance(v,list):
            for a,b in zip(v,w):assert torch.equal(a,b),k
        elif isinstance(v,torch.Tensor):assert torch.equal(v,w),k
        else:assert v==w,k
    # Authorized lossless migration; all policy exports remain untouched.
    old.unlink()
    result.update(exact_tensor_roundtrip=True,legacy_removed=True)
    (root/'checkpoint_compression_20261101.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
