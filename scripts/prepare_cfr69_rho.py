"""Pin the completed hybrid snapshot and verify the R adapter on the VM."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from liars_poker.training.hybrid_p2 import load_p2_tables
from scripts.cfr69_four_storage import save_json


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--hybrid',type=Path,required=True);ap.add_argument('--check',action='store_true')
    a=ap.parse_args();torch.set_num_threads(1)
    ev=a.hybrid.parent.parent/'evaluations'/a.hybrid.name
    if json.loads((ev/'progress.json').read_text())['status']!='complete':raise ValueError('Wait for S evaluation')
    metrics=json.loads((ev/'metrics.json').read_text())
    if len(metrics)!=8:raise ValueError('Incomplete S evaluation')
    source=[a.hybrid/'p2_tables.pt.zst',a.hybrid/'p1_tables.pt.zst']+[a.hybrid/'average_policy'/f for f in ('metadata.json','blobs.npz')]
    identity={str(p):digest(p) for p in source}
    a.root.mkdir(parents=True,exist_ok=True);target=a.root/'seed_s'
    target.mkdir(exist_ok=True)
    if (a.root/'frozen_s.json').exists():
        if json.loads((a.root/'frozen_s.json').read_text())['hashes']!=identity:raise ValueError('Pinned S changed')
    if not (target/'complete.json').exists():
        tables=load_p2_tables(a.hybrid/'p2_tables.pt.zst')
        for name,t in zip(('p2_first.npy','p2_second_packed.npy'),tables):np.save(target/name,t.numpy())
        save_json(target/'complete.json',dict(format='p2-first-and-packed-second-v1',
            suffix_policy=str(a.hybrid/'average_policy'),suffix_blobs_sha256=identity[str(a.hybrid/'average_policy/blobs.npz')],
            source_hybrid=str(a.hybrid)))
    save_json(a.root/'frozen_s.json',dict(snapshot=str(a.hybrid),hashes=identity,
        p2_tables=str(target),suffix=str(a.hybrid/'average_policy'),evaluation=metrics))
    if not a.check:return
    from scripts.cfr69_neural_suffix_policy import SuffixPolicy,responder
    from scripts.cfr69_r_policy import RPolicy,make_responder
    from scripts.evaluate_cfr69_neural_suffix import play as hybrid_play
    from scripts.evaluate_cfr69_r import play as r_play
    from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout,deal_distribution
    from scripts.benchmark_cfr69_p2_four_claim import setup
    from types import SimpleNamespace
    t=time.time();rng=np.random.default_rng(2026102631)
    h=SuffixPolicy(a.hybrid/'average_policy',a.hybrid,a.hybrid)
    p=RPolicy(a.hybrid/'average_policy',target,group_kernel='native')
    maxrow=0.
    for depth in (1,3,5,7,11):
        claims=np.array([np.sort(rng.choice(69,depth,replace=False)) for _ in range(256)])
        hist=torch.zeros((256,69),device='cuda');hist.scatter_(1,torch.as_tensor(claims,device='cuda'),1)
        last=torch.as_tensor(claims[:,-1],device='cuda');hand=torch.arange(256,device='cuda')%126
        x=p.probs(hist,last,hand,depth);y=h.probs(hist,last,hand,depth)
        maxrow=max(maxrow,float((x-y).abs().max()));torch.testing.assert_close(x,y,atol=1e-7,rtol=0)
    bp=make_responder(p);bh=responder(h);maxreach=0.;agreements=0
    for depth in (0,2,4,6):
        for _ in range(4):
            cs=np.sort(rng.choice(50,depth,replace=False));hid=sum(1<<int(c) for c in cs)
            xr=bp._reach(hid,0);yr=bh._reach(hid,0)
            maxreach=max(maxreach,float(abs(xr-yr).max()));np.testing.assert_allclose(xr,yr,atol=1e-12,rtol=0)
            xc=bp.depth_one_choices_many([hid]*126,np.arange(126),0)
            yc=bh.depth_one_choices_many([hid]*126,np.arange(126),0)
            np.testing.assert_array_equal(xc,yc);agreements+=len(xc)
    pairs,w=deal_distribution(p.spec,p.engine.hands);deal=pairs[rng.choice(len(pairs),2048,p=w)]
    draw=rng.random((len(deal),70),dtype=np.float32)
    actual=(1-r_play(p,'D1',deal[:,0],deal[:,1],draw,br=bp))/2
    expected=hybrid_play(h,1,deal,draw,br=bh)
    np.testing.assert_allclose(actual,expected,atol=3e-6,rtol=0)
    replay=float(abs(actual-expected).max())
    p.engine.responder=None;h.engine.responder=None
    bpath='artifacts/cfr69_opening_rollout_bench_20261020/base_policy'
    jpath='artifacts/cfr69_opening_rollout_bench_20261020/j_policy'
    fixed=[]
    for name,path in [('B',bpath),('J',jpath),('S',str(a.hybrid/'average_policy'))]:
        e=BatchedOpeningRollout(path,'cuda')
        actual=(1-r_play(p,name,deal[:,0],deal[:,1],draw,j=e))/2
        expected=hybrid_play(h,1,deal,draw,other=e)
        np.testing.assert_allclose(actual,expected,atol=3e-6,rtol=0)
        args=SimpleNamespace(opponent='b',blueprint=str(a.hybrid/'average_policy'),opponent_policy=path,j_policy=jpath)
        mixed,_=setup(args)
        features=torch.cat((e.hand_features[torch.arange(126,device='cuda')],torch.eye(69,device='cuda')[:1].repeat(126,1)),1)
        torch.testing.assert_close(mixed.model[0](features),e.model[0](features),atol=0,rtol=0)
        torch.testing.assert_close(mixed.model[1](features),p.engine.model[1](features),atol=0,rtol=0)
        fixed.append(name)
    save_json(a.root/'checks.json',dict(row_max_error=maxrow,range_max_error=maxreach,
        identical_responder_choices=agreements,whole_game_d1_max_error=replay,
        fixed_opponent_parity=fixed,seconds=time.time()-t))
    print(json.dumps(json.loads((a.root/'checks.json').read_text())),flush=True)


if __name__=='__main__':main()
