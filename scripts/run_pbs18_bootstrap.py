"""Warm-started bounded-search value iteration, with exact small-game evaluation.

No new terminal teacher is constructed for early positions. Frozen target
networks supply depth-four leaves; only <=6-raise late games get terminal labels.
This is not a from-scratch or theorem-certified ReBeL reproduction.
"""
import argparse,gc,json,os,subprocess,sys,time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs18_core import Tree,game18,normalize
from scripts.pbs18_search_audit import block_policy
from scripts.pbs18_value_v2 import load_value_model,valid_range
from scripts.pbs18_terminal_gpu import solve_terminal
from scripts.refine_pbs18_search_values import DenseCollector
from scripts.run_pbs18_iterative import GROUPS,broad_ranges,save,metrics

KEYS=('last','actor','x','y','v0','v1','gap')


def concatenate(rows):return {k:torch.cat([r[k] for r in rows]) for k in KEYS}


def project_targets(d,x,y,values):
    """Finite-budget targets: preserve zero sum and legal utility bounds."""
    marg=[normalize(x*(y@d.T)),normalize(y*(x@d))]
    shift=sum((marg[s]*values[s]).sum(1) for s in (0,1))/2
    centred=[v-shift[:,None] for v in values]
    scale=torch.maximum(centred[0].abs().amax(1),centred[1].abs().amax(1)).clamp_min(1)
    return [z/scale[:,None] for z in centred],float((scale>1.0001).float().mean())


@torch.no_grad()
def search_targets(tree,model,x,y,updates):
    if len(tree.boundary):
        result=tree.solve(x,y,updates=updates,model=model,compute_values=True,evaluate_result=False)
        values=result['values'];gap=x.new_full((len(x),),-1)
    else:
        result=solve_terminal(tree,x,y,updates=updates)
        # Handwise BR targets cover zero-own-reach hands too. Only small terminal
        # games are solved here; their finite CFR gaps are measured explicitly.
        values=result['br_values'];gap=result['gap_percent']
    values,clipped=project_targets(tree.d,x,y,values)
    return values,gap,clipped


@torch.no_grad()
def collect_requests(tree,policy,collector,count,seed,min_last=0):
    gathered=collector.requests();ones=tree.d.new_ones((1,tree.h))
    r=tree.reaches(policy,ones,ones)
    mass=((r[0]@tree.d)*r[1]).sum(2)[0]
    result={}
    for last,actor in GROUPS:
        if last<min_last:continue  # Cannot be a neural leaf of this deployment.
        chunks=[]
        key=(last,actor)
        # Up to half: leaf beliefs from intermediate CFR iterates.
        if key in gathered:
            x,y=gathered[key];n=min(count//2,len(x))
            ix=torch.randperm(len(x))[:n];chunks.append((x[ix],y[ix]))
        # Up to one quarter: beliefs from the deployed policy's actual histories.
        ids=((tree.lasts==last)&(tree.actors==actor)&(mass>1e-12)).nonzero().flatten()
        if len(ids):
            n=min(count//4,len(ids));ix=ids[torch.multinomial(mass[ids].sqrt(),n,replacement=False)]
            chunks.append((valid_range(r[0][0,ix]).cpu(),valid_range(r[1][0,ix]).cpu()))
        used=sum(len(x) for x,_ in chunks)
        chunks.append(broad_ranges(count-used,seed+last*5+actor))
        result[key]=(torch.cat([p[0] for p in chunks]),torch.cat([p[1] for p in chunks]))
    return result


def main(a):
    torch.set_num_threads(1);torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    d,t,c=game18('cuda');full=Tree(d,t,-1,0);root=d.new_full((1,10),.1)
    def log(kind,**kw):
        row=dict(kind=kind,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
        print(json.dumps(row),flush=True)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        temp=out/'status.tmp';temp.write_text(json.dumps(row,indent=2));temp.replace(out/'status.json')
    log('configuration',config=vars(a),early_terminal_teachers=False)
    model_path=a.model;history=[];replay=[]
    initial_data=torch.load(a.anchor_data,weights_only=True)
    mask=initial_data['last']>=11  # At most six higher claims remain.
    anchors={k:v[mask] for k,v in initial_data.items() if k in KEYS}
    # Bound retained anchors. All historical early exact labels are excluded.
    if len(anchors['x'])>8192:
        ix=torch.randperm(len(anchors['x']))[:8192];anchors={k:v[ix] for k,v in anchors.items()}
    for rnd in range(1,a.rounds+1):
        folder=out/f'round{rnd:02d}';folder.mkdir(exist_ok=True)
        summary=folder/'summary.json'
        if summary.exists():
            z=json.loads(summary.read_text());model_path=z['selected_model'];history.append(z)
            replay.append(torch.load(folder/'targets.pt',weights_only=True));continue
        torch.manual_seed(a.seed+1009*rnd);start=time.perf_counter()
        net=load_value_model(model_path,d,t,c)
        collector=DenseCollector(cap=a.per_group,per_observation=8)
        log('collect',round=rnd,target_model=model_path)
        pi=block_policy(full,net,root,root,updates=a.search_updates,depth=a.depth,exact_tail=4,
            mode='average',collector=collector,observe_every=16,batch=8192,max_local_nodes=150000)
        ev=full.evaluate(pi,root,root);incumbent=float(ev['gap_percent'][0])
        requests=collect_requests(full,pi,collector,a.per_group,a.seed+1009*rnd,min_last=a.depth-1)
        save(folder/'requests.pt',requests)
        log('collected',round=rnd,states=sum(len(x) for x,y in requests.values()),incumbent_gap_percent=incumbent,seconds=time.perf_counter()-start)
        del pi,collector;gc.collect();torch.cuda.empty_cache()
        target_rows=[]
        label_start=time.perf_counter()
        for (last,actor),(xx,yy) in requests.items():
            path=folder/'labels'/f'{last:02d}_{actor}.pt'
            if path.exists():target_rows.append(torch.load(path,weights_only=True));continue
            terminal=17-last<=a.exact_tail
            tree=Tree(d,t,last,actor,depth=None if terminal else a.depth)
            # Four-step search can also naturally reach the end with <=4 raises.
            xx=xx.cuda();yy=yy.cuda();batch=min(4096,max(1,a.node_budget//tree.n))
            values=[torch.empty_like(xx),torch.empty_like(yy)];gap=xx.new_full((len(xx),),-1)
            group_start=time.perf_counter();clipped=[]
            for begin in range(0,len(xx),batch):
                end=begin+batch;iters=a.search_updates
                v,g,cl=search_targets(tree,net,xx[begin:end],yy[begin:end],iters)
                if not len(tree.boundary):
                    while float(g.max())>.05 and iters<16384:
                        iters*=4;v,g,cl=search_targets(tree,net,xx[begin:end],yy[begin:end],iters)
                for s in (0,1):values[s][begin:end]=v[s]
                gap[begin:end]=g;clipped.append(cl)
            row=dict(last=torch.full((len(xx),),last,dtype=torch.long),actor=torch.full((len(xx),),actor,dtype=torch.long),
                     x=xx.cpu(),y=yy.cpu(),v0=values[0].cpu(),v1=values[1].cpu(),gap=gap.cpu())
            save(path,row);target_rows.append(row)
            log('target_group',round=rnd,last=last,actor=actor,states=len(xx),terminal=not len(tree.boundary),
                gap_max=float(gap.max()),clipped_fraction=sum(clipped)/len(clipped),seconds=time.perf_counter()-group_start)
            del tree,xx,yy,values;gc.collect();torch.cuda.empty_cache()
        targets=concatenate(target_rows);save(folder/'targets.pt',targets);replay.append(targets)
        # Refit against bounded replay; half of each batch is the fresh search data.
        retained=concatenate([anchors]+replay[-4:-1])
        training=concatenate([retained,targets]);save(folder/'training.pt',training)
        log('fit_start',round=rnd,label_seconds=time.perf_counter()-label_start,
            fresh_states=len(targets['x']),retained_states=len(retained['x']),terminal_anchor_states=len(anchors['x']))
        command=[sys.executable,'-u','scripts/train_pbs18_value_v2.py','--out',str(folder/'fit'),
            '--data',str(folder/'training.pt'),'--initialize',model_path,'--steps',str(a.fit_steps),
            '--check','1000','--lr','.00015','--fresh-start',str(len(retained['x'])),
            '--select-depth',str(a.depth),'--seed',str(a.seed+rnd)]
        subprocess.run(command,check=True)
        candidate=str(folder/'fit/model.pt');new_net=load_value_model(candidate,d,t,c)
        pi=block_policy(full,new_net,root,root,updates=a.search_updates,depth=a.depth,exact_tail=4,
            mode='average',batch=8192,max_local_nodes=150000)
        ev=full.evaluate(pi,root,root)
        score={k:float(ev[k][0]) for k in ('gap_percent','p1_win','p2_win')}
        save(folder/'policy.pt',dict(policy=pi.cpu(),result=score))
        selected=candidate if score['gap_percent']<incumbent-1e-4 else model_path
        z=dict(round=rnd,source_model=model_path,selected_model=selected,incumbent_gap_percent=incumbent,
            **score,seconds=time.perf_counter()-start,fresh_states=len(targets['x']),
            early_terminal_teachers=False)
        summary.write_text(json.dumps(z,indent=2));history.append(z)
        (out/'summary.json').write_text(json.dumps(history,indent=2));model_path=selected
        log('round_complete',**z)
        del net,new_net,pi;gc.collect();torch.cuda.empty_cache()
    log('complete',selected_model=model_path,rounds=len(history))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',default='artifacts/pbs18_20261103/targeted_depth4/round01/fit/model.pt')
    ap.add_argument('--out',default='artifacts/pbs18_20261103/bootstrap_depth4')
    ap.add_argument('--anchor-data',default='artifacts/pbs18_20261103/iterative/training03.pt')
    ap.add_argument('--rounds',type=int,default=4);ap.add_argument('--per-group',type=int,default=128)
    ap.add_argument('--depth',type=int,default=4);ap.add_argument('--exact-tail',type=int,default=6)
    ap.add_argument('--search-updates',type=int,default=256);ap.add_argument('--fit-steps',type=int,default=5000)
    ap.add_argument('--node-budget',type=int,default=100000);ap.add_argument('--seed',type=int,default=7741)
    main(ap.parse_args())
