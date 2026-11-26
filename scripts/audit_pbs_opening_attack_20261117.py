"""CPU-only exact restricted attack on N006's preserved opening, no GPU pause."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
import argparse,gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs18_core import Tree
from scripts.pbs_opening_call_attack import OpeningCallAttack,hybrid_realization_mean
from scripts.pbs_d1_precision import file_sha

OUT=Path('artifacts/pbs_opening_audit_20261117')

def write(name,value):
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/name;temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2));temp.replace(path)

def log(**kw):
    item=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
    print(json.dumps(item),flush=True);write('status.json',item)

def describe(engine,result,counts):
    tr=engine.tree;extra={}
    if engine.defender==0 and 1 in engine.choices:
        edges=tr.levels[0]['raises']
        mass=engine.moments(edges) @ engine.deal
        attack=engine.values[1]
        calls=engine.choices[1]==0
        rows=[]
        for i in range(len(edges)):
            prob=float(mass[i].sum());win=prob-float(attack[i].sum())
            rows.append(dict(opening=int(tr.column[edges[i]]),probability=prob,
                defender_win_mass=win,conditional_defender_win=win/prob if prob else None,
                loss_relative_half=prob/2-win,attacker_call_mass=float((mass[i]*calls[i]).sum())))
        extra['opening_breakdown']=rows
        extra['first_attacker_call_probability']=sum(r['attacker_call_mass'] for r in rows)
    if engine.defender==1:
        choice=engine.choices[0][0];mass=engine.deal.sum(0)
        extra['attacker_openings']=[dict(opening=i,probability=float(mass[choice==i].sum())) for i in range(1,tr.k+1)]
        extra['attacker_opening_by_hand']=[dict(hand=list(map(int,counts[h])),opening=int(choice[h])) for h in range(tr.h)]
    return dict(**result,**extra)

def run(hybrid=None):
    torch.set_num_threads(2);started=time.perf_counter()
    d,t,c=game55('cpu');tree=Tree(d,t,-1,0,depth=4,shared_calls=True)
    tag='hybrid152k' if hybrid else 'n006'
    if hybrid:
        from liars_poker.training.prefix_storage import load_prefix
        from liars_poker.core import GameSpec
        state=load_prefix(hybrid)
        manifest=dict(identity=dict(policy=tag,prefix_sha256=file_sha(Path(hybrid)/'hybrid_prefix.pt')))
        mean=hybrid_realization_mean(tree,state['average'],GameSpec.from_dict(state['spec']),c)
        del state;gc.collect()
    else:
        source=Path('artifacts/pbs_n006_precision_20261117/opening')
        manifest=json.loads((source/'manifest.json').read_text())
        log(kind='verifying_saved_opening')
        assert file_sha(source/'mean.npy')==manifest['arrays']['mean']['sha256']
        mean=np.load(source/'mean.npy',mmap_mode='r')
    log(kind='tree_ready',nodes=tree.n,edges=tree.e,mean_gib=mean.nbytes/2**30)
    rows=[]
    for seat in (0,1):
        for one in (True,False):
            log(kind='exact_attack',defender=seat,short=one)
            engine=OpeningCallAttack(tree,mean,seat)
            result=engine.solve(one_decision=one)
            rows.append(describe(engine,result,c.numpy()))
            write(f'{tag}_p{seat+1}_{"short" if one else "two"}.json',rows[-1])
            log(kind='exact_result',**{k:v for k,v in result.items() if k!='root_attacker_mass_values'})
            del engine;gc.collect()
    result=dict(source=manifest['identity'],rows=rows,seconds=time.perf_counter()-started,
        caveat='Exact enumeration conditional on saved float32 realization moments. No gameplay sampling, continuation assumption, or private-draw observation. Restricted legal attackers, not unrestricted best responses.')
    write(f'{tag}_results.json',result);log(kind='complete',seconds=result['seconds'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hybrid');a=p.parse_args();run(a.hybrid)
