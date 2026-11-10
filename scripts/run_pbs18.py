"""18-claim PBS value experiment: exact references, neural fits and full-BR tests.

Run on the dedicated VM. No production policy or pause marker is modified.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from scripts.pbs18_core import Tree,ValueNet,game18,normalize


def write(path,value):
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)


def summarize(x):
    x=x.detach().float().cpu()
    return dict(mean=float(x.mean()),median=float(x.median()),p90=float(x.quantile(.9)),max=float(x.max()))


def record(out,kind,**fields):
    row=dict(kind=kind,time=time.time(),**fields)
    with (out/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    write(out/'status.json',row);print(json.dumps(row),flush=True)


def random_ranges(count,h,device,seed):
    """Full-support PBS likelihood factors with broad and sharply concentrated cases."""
    rng=np.random.default_rng(seed)
    scale=rng.choice([.25,.75,1.5,3.],size=(count,1))
    a=rng.normal(size=(count,h))*scale;b=rng.normal(size=(count,h))*scale
    x=torch.tensor(a,device=device,dtype=torch.float32).softmax(1)
    y=torch.tensor(b,device=device,dtype=torch.float32).softmax(1)
    # This is a random-range supplement, not claimed to be on-policy self-play.
    return .99*x+.01/h,.99*y+.01/h


def feature_batch(rows,device):
    return {k:torch.cat([r[k] for r in rows]).to(device) for k in ('last','actor','x','y','v0','v1','gap')}


@torch.no_grad()
def score_model(model,data):
    v=model(data['last'],data['x'],data['y'],data['actor'])
    m=model.marginals(data['x'],data['y'])
    e=[v[i]-data['v'+str(i)] for i in (0,1)]
    rmse=((e[0].square()*m[0]).sum(1)/2+(e[1].square()*m[1]).sum(1)/2).sqrt()
    return dict(weighted_rmse=summarize(rmse),hand_rmse=float(torch.cat(e,1).square().mean().sqrt()),
                zero_sum_max=float(((v[0]*m[0]).sum(1)+(v[1]*m[1]).sum(1)).abs().max()))


@torch.no_grad()
def repeated_policy(tree,model,x,y,updates=64,depth=2,seed=None,batch=256,
                    independent_iterations=False,exact_tail=0,collector=None):
    """Unguarded per-action replanning diagnostic; not safe ReBeL deployment.

Freeze each local iterate using a public-history seed, then exactly attack it.

The seed is fixed and revealed to this diagnostic attacker. Thus the reported
full-BR gaps are seed-conditioned, not exact hidden-seed-mixture exploitability.
"""
    p=tree.uniform.expand(len(x),-1,-1).clone()
    reach=[p.new_zeros((len(x),tree.n,tree.h)) for _ in range(2)]
    reach[0][:,0]=x;reach[1][:,0]=y
    rng=np.random.default_rng(seed if seed is not None else 0)
    for level in tree.levels:
        actor=level['actor']
        for last in tree.lasts[level['nodes']].unique().tolist():
            nodes=level['nodes'][tree.lasts[level['nodes']]==last]
            if last==tree.k-1:continue
            small=Tree(tree.d,tree.t,last,actor,depth=None if tree.k-last-1<=exact_tail else depth)
            root_edges=(small.parent==0).nonzero().flatten()
            # Each group shares the same legal action columns.
            edges=tree.offsets[nodes,None]+torch.arange(len(root_edges),device=tree.device)[None]
            xx=normalize(reach[0][:,nodes].reshape(-1,tree.h));yy=normalize(reach[1][:,nodes].reshape(-1,tree.h))
            # Explicit range convention for histories with zero support.
            xx=torch.where(xx.sum(1,keepdim=True)>0,xx,torch.full_like(xx,1/tree.h))
            yy=torch.where(yy.sum(1,keepdim=True)>0,yy,torch.full_like(yy,1/tree.h))
            result=[]
            for begin in range(0,len(xx),batch):
                # One shared random draw within a compute batch is a fixed-seed
                # diagnostic implementation, not a claimed ReBeL deployment.
                count=len(xx[begin:begin+batch])
                draws=None if seed is None else rng.choice(np.arange(1,updates+1),size=count if independent_iterations else None,
                                                          p=np.arange(1,updates+1)/(updates*(updates+1)/2))
                iteration=None if draws is None or independent_iterations else int(draws)
                observer=None if collector is None or not collector.wants(small) else lambda it,p,r:collector.observe(small,r,it)
                solved=small.solve(xx[begin:begin+batch],yy[begin:begin+batch],updates=updates,
                                   model=model if len(small.boundary) else None,sample_iteration=iteration,graph=True,
                                   sample_iterations=draws if independent_iterations else None,
                                   observer=observer,observe_every=max(1,updates//4),compute_values=False,evaluate_result=False)
                pi=solved['policy'] if seed is None else solved['sampled_policy']
                result.append(pi[:,root_edges])
            chosen=torch.cat(result).reshape(len(x),len(nodes),len(root_edges),tree.h)
            # Tiny explicit exploration defines off-path beliefs and is included
            # in the policy which the exact best response subsequently attacks.
            chosen=.9999*chosen+.0001*small.uniform[:,root_edges]
            p[:,edges.flatten()]=chosen.reshape(len(x),-1,tree.h)
        ed=level['raises'];par=tree.parent[ed];ch=tree.child[ed]
        for s in (0,1):reach[s][:,ch]=reach[s][:,par]*(p[:,ed] if actor==s else 1)
    return p


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.manual_seed(a.seed);np.random.seed(a.seed)
    device=torch.device(a.device);d,t,c=game18(device)
    if device.type=='cuda':
        torch.backends.cuda.matmul.allow_tf32=False
        torch.use_deterministic_algorithms(True)
    record(out,'starting',config=vars(a),utility='signed +/-1; gap_percent=50*NashConv',
           stages=['correctness/timing','full-game reference','PBS labels','value fits','search/full-BR diagnostics'])
    train=[];test=[];held=[]
    # Short real-device correctness check, including CUDA graph/eager agreement.
    x,y=random_ranges(2,10,device,a.seed)
    small=Tree(d,t,15,0)
    eager=small.solve(x,y,updates=32,graph=False);fast=small.solve(x,y,updates=32,graph=True)
    torch.testing.assert_close(eager['policy'],fast['policy'],rtol=2e-4,atol=2e-5)
    boundary=Tree(d,t,13,0,depth=2);net=ValueNet(d,t,c,width=32).to(device)
    eager=boundary.solve(x,y,updates=8,model=net,graph=False)
    fast=boundary.solve(x,y,updates=8,model=net,graph=True)
    torch.testing.assert_close(eager['policy'],fast['policy'],rtol=2e-4,atol=2e-5)
    for seat in (0,1):torch.testing.assert_close(eager['values'][seat],fast['values'][seat],rtol=2e-4,atol=2e-5)
    record(out,'device_check_passed',terminal_and_neural_graph_agreement=True)
    # Sweep up to a genuinely useful GPU batch, reporting setup plus solve cost.
    timings=[]
    for b in (16,64,256):
        xx,yy=random_ranges(b,10,device,100+b);tree=Tree(d,t,11,0)
        if device.type=='cuda':torch.cuda.synchronize()
        start=time.perf_counter();tree.solve(xx,yy,updates=32)
        if device.type=='cuda':torch.cuda.synchronize()
        timings.append(dict(batch=b,seconds=time.perf_counter()-start))
        timings[-1]['roots_per_second']=b/timings[-1]['seconds']
    record(out,'batch_sweep',timings=timings)
    # A full reference makes exploitability measurable from the actual opening.
    full=Tree(d,t,-1,0);xx=torch.full((1,10),.1,device=device);yy=xx.clone()
    if a.probe:
        start=time.perf_counter()
        e=full.solve(xx,yy,updates=4,graph=False)
        f=full.solve(xx,yy,updates=4,graph=True)
        torch.testing.assert_close(e['policy'],f['policy'],rtol=3e-4,atol=3e-5)
        record(out,'full_game_graph_check',seconds=time.perf_counter()-start,gap_percent=summarize(f['gap_percent']))
        start=time.perf_counter();f=full.solve(xx,yy,updates=64,graph=True)
        record(out,'probe_complete',full_game_64_updates_seconds=time.perf_counter()-start,gap_percent=summarize(f['gap_percent']))
        return
    reference_path=out/'full_reference.pt'
    if reference_path.exists():
        saved=torch.load(reference_path,map_location=device,weights_only=True);policy=saved['policy']
    else:
        def progress(it,result):record(out,'full_reference',updates=it,gap_percent=summarize(result['gap_percent']))
        ref=full.solve(xx,yy,updates=a.reference_check,max_updates=a.reference_updates,
                       tolerance=a.teacher_tolerance,callback=progress)
        policy=ref['policy'];torch.save(dict(policy=policy.cpu(),updates=ref['updates']),reference_path)
    details=full.evaluate(policy,xx,yy,all_nodes=True)
    record(out,'full_reference_complete',gap_percent=summarize(details['gap_percent']))
    # Extract actual reference-policy PBSs, checking conditional full-BR gaps.
    r=details['reaches'];mass=(r[0]*(r[1]@d.T)).sum(2)
    conditional_gap=50*((details['node_br'][0]*r[0]).sum(2)+(details['node_br'][1]*r[1]).sum(2))/mass.clamp_min(1e-30)
    valid=(mass[0]>1e-12)&(conditional_gap[0]<=a.teacher_tolerance)&(full.lasts<17)
    collected=0
    for last in range(-1,17):
        for actor in (0,1):
            ids=(valid&(full.lasts==last)&(full.actors==actor)).nonzero().flatten()
            if not len(ids):continue
            n=min(len(ids),128)
            weights=mass[0,ids].sqrt();ids=ids[torch.multinomial(weights,n,replacement=False)]
            row=dict(last=full.lasts[ids].cpu(),actor=full.actors[ids].cpu(),
                     x=normalize(r[0][0,ids]).cpu(),y=normalize(r[1][0,ids]).cpu(),gap=conditional_gap[0,ids].cpu(),
                     v0=(details['node_values'][0][0,ids]/(r[1][0,ids]@d.T).clamp_min(1e-30)).cpu(),
                     v1=(details['node_values'][1][0,ids]/(r[0][0,ids]@d).clamp_min(1e-30)).cpu())
            cut=max(1,n//5)
            if n>=5:
                test.append({k:v[:cut] for k,v in row.items()});train.append({k:v[cut:] for k,v in row.items()})
            else:train.append(row)
            collected+=n
    record(out,'reference_positions',accepted=collected,conditional_gap_limit_percent=a.teacher_tolerance)
    del details,r,full,policy
    if device.type=='cuda':torch.cuda.empty_cache()
    # Full terminal subgame solves for unfamiliar, perturbed ranges.
    for remaining in range(a.max_remaining+1):
        last=17-remaining
        for actor in (0,1):
            label_path=out/f'labels_{last:02d}_{actor}.pt'
            if label_path.exists():saved=torch.load(label_path,map_location='cpu',weights_only=True)
            else:
                ntrain=max(2,a.train_per_group//(2**max(0,remaining-8)))
                ntest=max(2,a.test_per_group//(2**max(0,remaining-8)))
                n=ntrain+ntest
                x,y=random_ranges(n,10,device,a.seed+101*last+actor)
                tree=Tree(d,t,last,actor)
                start=time.perf_counter()
                ref=tree.solve(x,y,updates=a.teacher_check,max_updates=a.teacher_updates,tolerance=a.teacher_tolerance)
                row=dict(last=torch.full((n,),last,dtype=torch.long),actor=torch.full((n,),actor,dtype=torch.long),
                         x=x.cpu(),y=y.cpu(),v0=ref['values'][0].cpu(),v1=ref['values'][1].cpu(),gap=ref['gap_percent'].cpu())
                saved=dict(row=row,held_policy=ref['policy'][ntrain:].cpu(),updates=ref['updates'],ntrain=ntrain)
                torch.save(saved,label_path)
                record(out,'labels',last=last,actor=actor,remaining=remaining,roots=n,updates=ref['updates'],
                       seconds=time.perf_counter()-start,gap_percent=summarize(ref['gap_percent']))
            row=saved['row'];good=row['gap']<=a.teacher_tolerance
            tr=torch.arange(len(good))<saved['ntrain'];te=~tr
            if bool((good&tr).any()):train.append({k:v[good&tr] for k,v in row.items()})
            if bool((good&te).any()):test.append({k:v[good&te] for k,v in row.items()})
            held.append(dict(last=last,actor=actor,row={k:v[te] for k,v in row.items()},policy=saved['held_policy']))
    training=feature_batch(train,device);testing=feature_batch(test,device)
    torch.save(dict(train={k:v.cpu() for k,v in training.items()},test={k:v.cpu() for k,v in testing.items()},
                    note='Only reference labels passing conditional exact-BR tolerance'),out/'dataset.pt')
    record(out,'dataset_complete',train=len(training['x']),test=len(testing['x']))
    results=[]
    for residual in (False,True):
        name='centred_residual' if residual else 'direct_heads'
        torch.manual_seed(a.seed)
        model=ValueNet(d,t,c,width=a.width,residual=residual).to(device)
        optimizer=torch.optim.Adam(model.parameters(),lr=.001)
        best=float('inf');best_state=None
        for update in range(1,a.fit_updates+1):
            ids=torch.randint(len(training['x']),(a.fit_batch,),device=device)
            x,y=training['x'][ids],training['y'][ids]
            v=model(training['last'][ids],x,y,training['actor'][ids]);m=model.marginals(x,y)
            # Small uniform floor supervises rare hands as well as current reach.
            loss=sum(((pred-training['v'+str(s)][ids]).square()*(.9*m[s]+.1/10)).sum(1).mean() for s,pred in enumerate(v))/2
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
            if update%250==0 or update==a.fit_updates:
                metrics=score_model(model,testing)
                if metrics['weighted_rmse']['mean']<best:
                    best=metrics['weighted_rmse']['mean'];best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                record(out,'fit',architecture=name,update=update,loss=float(loss),**metrics)
        model.load_state_dict(best_state);model.eval()
        torch.save(dict(model=best_state,residual=residual,width=a.width),out/f'{name}.pt')
        architecture=dict(architecture=name,validation=score_model(model,testing),search=[])
        # Held-out PBSs are attacked through the entire remaining game; no D1.
        for entry in held:
            remaining=17-entry['last']
            if remaining not in (2,4,6,8):continue
            n=min(a.search_roots,len(entry['row']['x']))
            x=entry['row']['x'][:n].to(device);y=entry['row']['y'][:n].to(device)
            tree=Tree(d,t,entry['last'],entry['actor'])
            for updates in a.search_updates:
                start=time.perf_counter()
                # Fixed iteration seed permits an exact full-BR evaluation.
                pi=repeated_policy(tree,model,x,y,updates=updates,depth=2,seed=a.seed,batch=256)
                ev=tree.evaluate(pi,x,y)
                result=dict(architecture=name,last=entry['last'],actor=entry['actor'],remaining=remaining,
                    updates=updates,roots=n,seconds=time.perf_counter()-start,gap_percent=summarize(ev['gap_percent']),
                    teacher_gap_percent=summarize(entry['row']['gap'][:n]),
                    definition='exact full BR of fixed-seed repeated-search policy at held-out PBS; not whole-game or hidden-seed mixture exploitability')
                architecture['search'].append(result);record(out,'search_evaluation',**result)
                torch.save(dict(policy=pi.cpu(),x=x.cpu(),y=y.cpu(),result=result),out/f'{name}_search_{entry["last"]}_{entry["actor"]}_{updates}.pt')
        results.append(architecture)
        write(out/'results.json',results)
        if a.whole_game:
            tree=Tree(d,t,-1,0);x=torch.full((1,10),.1,device=device);y=x.clone()
            for updates in a.search_updates:
                start=time.perf_counter()
                record(out,'whole_game_search_started',architecture=name,updates=updates,
                       definition='fixed-seed deterministic search policy, seed known to exact BR')
                pi=repeated_policy(tree,model,x,y,updates=updates,depth=2,seed=a.seed,batch=2048)
                ev=tree.evaluate(pi,x,y)
                result=dict(architecture=name,updates=updates,seconds=time.perf_counter()-start,
                            gap_percent=float(ev['gap_percent'][0]),p1_win_percent=float(ev['p1_win'][0]),
                            p2_win_percent=float(ev['p2_win'][0]),definition='exact whole-game full BR, fixed public search seed; not hidden-seed mixture exploitability')
                architecture.setdefault('whole_game',[]).append(result)
                torch.save(dict(policy=pi.cpu(),result=result),out/f'{name}_whole_{updates}.pt')
                record(out,'whole_game_evaluation',**result);write(out/'results.json',results)
    record(out,'complete',results=results,next='Review reference gaps, value errors and exact conditional exploitability before full-game randomized handoff/self-play training.')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);ap.add_argument('--device',default='cuda')
    ap.add_argument('--probe',action='store_true')
    ap.add_argument('--seed',type=int,default=731);ap.add_argument('--reference-updates',type=int,default=2048)
    ap.add_argument('--reference-check',type=int,default=256);ap.add_argument('--teacher-check',type=int,default=256)
    ap.add_argument('--teacher-updates',type=int,default=2048);ap.add_argument('--teacher-tolerance',type=float,default=.1)
    ap.add_argument('--max-remaining',type=int,default=17);ap.add_argument('--train-per-group',type=int,default=128)
    ap.add_argument('--test-per-group',type=int,default=32);ap.add_argument('--width',type=int,default=128)
    ap.add_argument('--fit-updates',type=int,default=4000);ap.add_argument('--fit-batch',type=int,default=256)
    ap.add_argument('--search-roots',type=int,default=4);ap.add_argument('--search-updates',type=int,nargs='+',default=[32,128])
    ap.add_argument('--whole-game',action='store_true')
    args=ap.parse_args()
    try:main(args)
    except Exception:
        folder=Path(args.out);folder.mkdir(parents=True,exist_ok=True)
        record(folder,'failed',error=traceback.format_exc());raise
