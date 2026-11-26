"""Finite frozen-target query benchmark; reads cached PBSs, writes no attacker cache."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,gc,io,json,sqlite3,sys,time,zlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_matrix_extension import make_agent
from scripts.pbs_block_response_service import observe_block

ROOT=Path('artifacts/pbs_n006_precision_20261117');OUT=Path('artifacts/pbs_opening_audit_20261117')

def run(single_reference=False):
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.7)
    d,t,c=game55('cuda');search=make_agent('N006',d,t,c,{}).search
    db=sqlite3.connect(f'file:{ROOT/"queries_p1.sqlite"}?mode=ro',uri=True);groups={}
    for hid,blob in db.execute('SELECT hid,data FROM block_arrays WHERE kind="block_state"'):
        history=int(hid,16)
        if history.bit_count()!=4:continue
        last=history.bit_length()-1
        if last>45 or len(groups.get(last,[]))>=4:continue
        with np.load(io.BytesIO(zlib.decompress(blob)),allow_pickle=False) as f:
            state=[torch.from_numpy(f[k].copy()) for k in sorted(f.files)]
        groups.setdefault(last,[]).append((history,state))
    db.close();eligible=[last for last,rows in groups.items() if len(rows)==4]
    assert len(eligible)>=2,eligible
    selected=[]
    for goal in (16,40):
        last=min((l for l in eligible if l not in selected),key=lambda l:abs(l-goal));selected.append(last)
    results=[];began=time.perf_counter()
    for last in selected:
        bundle=groups[last][:2] if single_reference else groups[last]
        count=len(bundle);x,y,own=[torch.cat([row[1][j] for row in bundle]) for j in range(3)]
        tree=search.tree(last,0);edges=torch.arange(int(tree.degrees[0]));draws=torch.full((len(x),),512,dtype=torch.long)
        reference=None
        for batch in ((1,4,8) if single_reference else (4,8,16,32)):
            gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();tick=time.perf_counter()
            try:
                with torch.no_grad():obs=observe_block(search,last,x,y,512,draws,edges,[],batch=batch)
                weighted=obs.mean[obs.inverse].double()*own[:,None]
                # Four independent public histories, eight construction draws each.
                behavior=weighted.reshape(count,8,len(edges),len(d)).mean(1)
                behavior=behavior/behavior.sum(1,keepdim=True).clamp_min(1e-300)
                posterior=d.cpu().double()[None]*own.reshape(count,8,len(d)).mean(1)[:,None]
                hand_weights=posterior.sum(1);hand_weights/=hand_weights.sum(1,keepdim=True)
                truth=t.cpu().double()
                payoff=behavior[:,0,None]*truth[:,:,last][None]
                payoff+=torch.einsum('bey,xye->bxy',behavior[:,1:],1-truth[:,:,last+1:])
                action_value=(posterior*payoff).sum(2)/posterior.sum(2).clamp_min(1e-300)
                if reference is None:reference=behavior.clone();reference_value=action_value.clone()
                delta=(behavior-reference).abs()
                error=action_value-reference_value;attacker_weight=posterior.sum(2);attacker_weight/=attacker_weight.sum(1,keepdim=True)
                row=dict(last=last,batch=batch,requested_pbs=len(x),unique_pbs=obs.unique_rows,
                    histories=[str(z[0]) for z in bundle],seconds=time.perf_counter()-tick,
                    peak_gib=torch.cuda.max_memory_allocated()/2**30,max_probability_difference=float(delta.max()),
                    mean_hand_policy_l1=float(delta.sum(1).mean()),posterior_weighted_policy_l1=float((delta.sum(1)*hand_weights).sum(1).mean()),
                    max_D1_raise_value_difference=float(error.abs().max()),weighted_D1_raise_value_rmse=float((error.square()*attacker_weight).sum(1).mean().sqrt()),
                    finite=bool(torch.isfinite(behavior).all()))
                results.append(row);print(json.dumps(row),flush=True)
                (OUT/('response_batching_single_reference.json' if single_reference else 'response_batching.json')).write_text(json.dumps(dict(rows=results,seconds=time.perf_counter()-began),indent=2))
                del obs,behavior,weighted,delta
            except torch.cuda.OutOfMemoryError:
                print(json.dumps(dict(last=last,batch=batch,kind='memory_limit')),flush=True);break
    print(json.dumps(dict(complete=True,seconds=time.perf_counter()-began)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--single-reference',action='store_true');a=p.parse_args();run(a.single_reference)
