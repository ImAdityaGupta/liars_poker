"""Time a complete disposable export of the real round-six policy."""
from pathlib import Path
import sys,time,json,fcntl
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from scripts.showdown_four_meta_core import Game,load,FourCFR,write_json
from liars_poker.training.prefix_storage import load_prefix

root=ROOT/'artifacts/showdown_2v5_meta_20261031'
with (root/'rotation_owner.lock').open('a') as lock,(root/'owner.lock').open('a') as inner:
    for file in (lock,inner):fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert (root/'PAUSE_ROTATION').exists()
    torch.set_num_threads(1)
    start=time.perf_counter();g=Game(load(root/'baseline'))
    s=FourCFR(g,SimpleNamespace(options=8),1)
    s.restore(root/'solves/p2_06/checkpoint.pt.zst')
    loaded=time.perf_counter()
    out=root/'cfr_speed_20261102/packed_export'
    s.export(out,root/'baseline')
    exported=time.perf_counter()
    original=load_prefix(root/'solves/p2_06/policy_02000')
    fresh=load_prefix(out)
    for a,b in zip(original['average'],fresh['average']):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    result=dict(load_seconds=loaded-start,export_seconds=exported-loaded,
                exact_match=True,verification_seconds=time.perf_counter()-exported)
    write_json(root/'cfr_speed_20261102/export_result.json',result)
    print(json.dumps(result),flush=True)
