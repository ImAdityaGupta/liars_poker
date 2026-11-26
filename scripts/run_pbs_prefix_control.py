"""Exact-mean truncated-opening control for independently scored continuations.

Y is unchanged full-game payoff plus action controls. Z stops the same random
prefix by making the attacker CALL from its next decision onward, plus the
already accumulated prefix controls. E[Z] is computed exactly from the saved
opening realization moments. Thus Y + E[Z] - Z is unbiased at fixed coefficient1.
"""
import gc
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs18_core import Tree
from scripts.pbs_surrogate_attacker import load_opening_mean
from scripts.pbs_opening_call_attack import OpeningCallAttack
from scripts.run_pbs_surrogate_audit import SOURCE,OUT,open_db,read,summary
from scripts.run_pbs30 import atomic_json


def prefix_value(state,truth):
    if state['done']:return state['score']+state['controls'][1]
    h=state['history'];assert h.bit_count()==3
    joint=state['joint'][0].double();seat=state['seat'];last=h.bit_length()-1
    if seat==0:value=(joint*truth[:,:,last]).sum()
    else:
        cols,p,b=state['remaining'][h];p=p[0].double();p/=p.sum(0,keepdim=True)
        payoff=torch.zeros_like(joint)
        for i,a in enumerate(cols):
            payoff+=p[i][None]*(1-truth[:,:,last] if a==0 else truth[:,:,int(a)-1])
        value=(joint*payoff).sum()
    return float(value)+state['controls'][1]


def standard_mean(tree,topo,source):
    # Full4 base levels are preserved in GSG, but verify public node/edge keys
    # instead of assuming that two separate tree builders share array order.
    mean=torch.empty(tree.e,tree.h)
    for depth in range(4):
        nodes=tree.levels[depth]['nodes'];dest=[];src=[]
        for n in nodes.tolist():
            mask=tree.masks[n];other=topo.index[mask]
            ids=tree.levels[depth]['edges'] # no array copy
            start=int(tree.offsets[n]);degree=int(tree.degrees[n]);s=int(topo.offset[other])
            assert degree==int(topo.degree[other])
            assert np.array_equal(tree.column[start:start+degree].numpy(),topo.column[s:s+degree])
            dest.extend(range(start,start+degree));src.extend(range(s,s+degree))
        for begin in range(0,len(dest),8192):mean[dest[begin:begin+8192]]=source[src[begin:begin+8192]]
    return mean


def extend_only(start,stop,tags=None):
    torch.set_num_threads(2);_,truth,_=game55('cpu');truth=truth.double()
    path=OUT/'exact_prefix_controls.json';result=json.loads(path.read_text())
    for tag,ss in result.items():
        if tags is not None and tag not in tags:continue
        for seat in (0,1):
            for i in range(start,stop):
                state=torch.load(SOURCE/tag/'states'/f'p{seat+1}_{i:04d}.pt',map_location='cpu',weights_only=False)
                assert len(state['actions'])<=3,('Not an untouched prefix',tag,seat,i)
                ss[str(seat)]['values'][str(i)]=prefix_value(state,truth)
    atomic_json(path,result)
    print(json.dumps(dict(extended=[start,stop],targets=[tag for tag in result if tags is None or tag in tags])),flush=True)


def main():
    torch.set_num_threads(2);d,t,c=game55('cpu');tr=Tree(d,t,-1,0,depth=4,shared_calls=True);result={}
    for tag in ('HALF0','GSG','A011'):
        topo,source,meta=load_opening_mean(SOURCE/'preserved_openings'/tag)
        mean=standard_mean(tr,topo,source);del source,topo,meta;gc.collect();result[tag]={}
        for seat in (0,1):
            db=open_db(tag,seat);fixed={0:read(db,'decision',0)[0]} if seat==1 else None
            engine=OpeningCallAttack(tr,mean,seat);expected=1-engine.solve(fixed=fixed)['attacker_win_percent']/100
            optimized=engine.solve()['defender_win_percent']/100 if seat==1 else expected
            zs={}
            for i in range(32,64):
                state=torch.load(SOURCE/tag/'states'/f'p{seat+1}_{i:04d}.pt',map_location='cpu',weights_only=False)
                assert len(state['actions'])<=3
                zs[str(i)]=prefix_value(state,t.double())
            result[tag][str(seat)]=dict(expected=expected,optimized_early_then_call=optimized,values=zs)
            print(json.dumps(dict(tag=tag,seat=seat,expected=expected,optimized_early_then_call=optimized,z_mean=float(np.mean(list(zs.values()))))),flush=True)
            db.close();del engine;gc.collect()
        del mean;gc.collect()
    atomic_json(OUT/'exact_prefix_controls.json',result)
    summaries={}
    for mode in ('cached','surrogate','short16','short64'):
        summaries[mode]={}
        for tag in result:
            ss={}
            for seat in (0,1):
                records=[json.loads(p.read_text()) for p in (OUT/'confirm'/mode/tag/'records').glob(f'p{seat+1}_*.json')]
                if not records:continue
                raw=np.array([r['score']+r['controls'][1] for r in records]);ctrl=result[tag][str(seat)]
                z=np.array([ctrl['values'][str(r['index'])]-ctrl['expected'] for r in records])
                ss[str(seat)]=dict(primary=summary(raw),opening_corrected=summary(raw-z),
                    variance_ratio=float(np.var(raw-z)/np.var(raw)),mean_adjustment=float(-z.mean()))
            summaries[mode][tag]=ss
    atomic_json(OUT/'prefix_control_pilot.json',summaries)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--extend-only',action='store_true');parser.add_argument('--start',type=int,default=16);parser.add_argument('--stop',type=int,default=32)
    parser.add_argument('--tags')
    args=parser.parse_args()
    if args.extend_only:extend_only(args.start,args.stop,args.tags.split(',') if args.tags else None)
    else:main()
