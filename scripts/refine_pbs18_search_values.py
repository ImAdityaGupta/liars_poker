"""Targeted supervised aggregation at deployed block-search leaf beliefs."""
import argparse,gc,json,os,sys,time,subprocess
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('PBS_TERMINAL_BACKEND','fused')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs18_core import Tree,game18,normalize
from scripts.pbs18_value_v2 import load_value_model,valid_range
from scripts.pbs18_search_audit import block_policy
from scripts.run_pbs18_iterative import GROUPS,cat,label_groups,save,metrics


class DenseCollector:
    """Random-priority reservoir; later iterations cannot be crowded out by early ones."""
    def __init__(self,cap=2048,per_observation=16):
        self.cap=cap;self.per_observation=per_observation;self.rows={};self.keys={}
    def wants(self,tree):return bool(len(tree.boundary))
    def observe(self,tree,r,iteration):
        ids=tree.boundary
        for last in tree.lasts[ids].unique().tolist():
            key=(last,(tree.actor+tree.depth)%2)
            if key not in GROUPS:continue
            selected=ids[tree.lasts[ids]==last]
            x=valid_range(r[0][:,selected].reshape(-1,tree.h))
            y=valid_range(r[1][:,selected].reshape(-1,tree.h))
            n=min(len(x),self.per_observation)
            ix=torch.randperm(len(x),device=x.device)[:n]
            xy=torch.cat((x[ix],y[ix]),1).cpu();priority=torch.rand(n)
            self.rows[key]=torch.cat((self.rows.get(key,torch.empty(0,20)),xy))
            self.keys[key]=torch.cat((self.keys.get(key,torch.empty(0)),priority))
            if len(self.rows[key])>2*self.cap:
                keep=self.keys[key].topk(self.cap).indices
                self.rows[key]=self.rows[key][keep];self.keys[key]=self.keys[key][keep]
    def requests(self):
        result={}
        for key in sorted(self.rows):
            rows=self.rows[key];priority=self.keys[key]
            _,idx=np.unique(np.round(rows.numpy(),6),axis=0,return_index=True)
            ix=torch.as_tensor(idx);ix=ix[priority[ix].argsort(descending=True)[:self.cap]]
            rows=rows[ix];result[key]=(rows[:,:10],rows[:,10:])
        return result


def main(a):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    root=Path(a.out);root.mkdir(parents=True,exist_ok=True)
    model_path=a.model;data_path=a.data
    if a.choose_best_depth4_from:
        candidates=[];source=Path(a.choose_best_depth4_from)
        for f in sorted(source.glob('round*/eval_depth4/block_average_256.pt')):
            score=torch.load(f,map_location='cpu',weights_only=True)['result']['gap_percent']
            candidates.append((score,f.parent.parent))
        score,best=min(candidates)
        model_path=str(best/'fit/model.pt')
        data_path=str(sorted(source.glob('round*/training.pt'))[-1])
        print(json.dumps(dict(kind='select_start',gap_percent=score,model=model_path,data=data_path)),flush=True)
    d,t,c=game18('cuda')
    def log(kind,**fields):
        row=dict(kind=kind,time=time.time(),**fields);print(json.dumps(row),flush=True)
        with (root/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        (root/'status.json').write_text(json.dumps(row,indent=2))
    for depth,tail in (() if a.skip_factorial else ((2,6),(4,4),(6,4),(6,6))):
        subprocess.run([sys.executable,'-u','scripts/pbs18_search_audit.py','--model',model_path,
            '--out',str(root/f'factorial_d{depth}_t{tail}'),'--only','block_average',
            '--depth',str(depth),'--exact-tail',str(tail),'--updates','256'],check=True)
    for rnd in range(1,a.rounds+1):
        folder=root/f'round{rnd:02d}';folder.mkdir(exist_ok=True)
        summary=folder/'summary.json'
        if summary.exists():
            z=json.loads(summary.read_text());model_path=z['model'];data_path=z['data'];continue
        torch.manual_seed(881+1009*rnd);start=time.perf_counter()
        net=load_value_model(model_path,d,t,c);training=torch.load(data_path,weights_only=True)
        requests_path=folder/'requests.pt'
        if requests_path.exists():requests=torch.load(requests_path,weights_only=False)
        else:
            collector=DenseCollector(cap=a.cap)
            tree=Tree(d,t,-1,0);x=d.new_full((a.seeds,10),.1)
            log('collecting',round=rnd,model=model_path)
            block_policy(tree,net,x,x,updates=a.search_updates,depth=a.collect_depth,seed=7021+rnd*101,
                exact_tail=4,collector=collector,observe_every=1)
            # Also cover the deterministic deployment path; a different leaf distribution.
            block_policy(tree,net,x[:1],x[:1],updates=a.search_updates,depth=a.collect_depth,
                exact_tail=4,collector=collector,observe_every=1,mode='average')
            requests=collector.requests()
            # A fresh-query holdout must not reproduce a previously fitted PBS,
            # including the equivalent state obtained by exchanging player roles.
            for key in list(requests):
                last,actor=key;old=training['last']==last
                oldx,oldy=training['x'][old],training['y'][old]
                swap=training['actor'][old,None]==1
                oldxy=torch.cat((torch.where(swap,oldy,oldx),torch.where(swap,oldx,oldy)),1)
                seen={r.tobytes() for r in np.round(oldxy.numpy(),6)}
                xx,yy=requests[key];xy=torch.cat((yy,xx),1) if actor else torch.cat((xx,yy),1)
                keep=torch.tensor([i for i,r in enumerate(np.round(xy.numpy(),6)) if r.tobytes() not in seen],dtype=torch.long)
                if len(keep):requests[key]=(xx[keep],yy[keep])
                else:del requests[key]
            save(requests_path,requests)
            log('requests_ready',round=rnd,states=sum(len(x) for x,y in requests.values()),
                groups={str(k):len(v[0]) for k,v in requests.items()},seconds=time.perf_counter()-start)
            del tree,collector;gc.collect();torch.cuda.empty_cache()
        opts=argparse.Namespace(teacher_updates=256,teacher_max=16384,teacher_node_budget=16777216,teacher_tolerance=.02)
        additions=label_groups(requests,folder/'labels',opts,folder,d,t)
        log('new_values',round=rnd,metrics=metrics(net,additions),seconds=time.perf_counter()-start)
        # Deterministic fresh-query holdout; keep it separate from all fit batches.
        permutation=torch.randperm(len(additions['x']));held=permutation[:max(1,len(permutation)//10)]
        keep=permutation[len(held):]
        validation=cat([torch.load(a.validation,weights_only=True),{k:v[held] for k,v in additions.items()}])
        fresh_start=len(training['x']);training=cat([training,{k:v[keep] for k,v in additions.items()}])
        new_data=folder/'training.pt';save(new_data,training);save(folder/'validation.pt',validation)
        del training,additions,net;gc.collect();torch.cuda.empty_cache()
        fit=folder/'fit'
        if not (fit/'model.pt').exists():
            cmd=[sys.executable,'-u','scripts/train_pbs18_value_v2.py','--out',str(fit),
                '--data',str(new_data),'--validation',str(folder/'validation.pt'),'--initialize',model_path,
                '--fresh-start',str(fresh_start),'--steps',str(a.fit_updates),'--lr',str(a.lr)]
            if a.uniform_loss:cmd.append('--uniform-loss')
            if a.collect_depth>=4:cmd.extend(['--select-depth','4','--check','4000'])
            subprocess.run(cmd,check=True)
        model_path=str(fit/'model.pt');data_path=str(new_data)
        subprocess.run([sys.executable,'-u','scripts/pbs18_search_audit.py','--model',model_path,
            '--out',str(folder/'eval'),'--only','block_average'],check=True)
        subprocess.run([sys.executable,'-u','scripts/pbs18_search_audit.py','--model',model_path,
            '--out',str(folder/'eval_depth4'),'--only','block_average','--depth','4','--exact-tail','6','--updates','256'],check=True)
        scores=[json.loads(l) for l in (folder/'eval/events.jsonl').read_text().splitlines()]
        result=dict(model=model_path,data=data_path,scores=scores,seconds=time.perf_counter()-start)
        summary.write_text(json.dumps(result,indent=2));log('round_complete',round=rnd,**result)
    log('complete',model=model_path,data=data_path)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='artifacts/pbs18_20261103/targeted')
    ap.add_argument('--model',default='artifacts/pbs18_20261103/capacity_rich/model.pt')
    ap.add_argument('--data',default='artifacts/pbs18_20261103/iterative/training03.pt')
    ap.add_argument('--validation',default='artifacts/pbs18_20261103/iterative/validation.pt')
    ap.add_argument('--rounds',type=int,default=4);ap.add_argument('--cap',type=int,default=2048)
    ap.add_argument('--seeds',type=int,default=8);ap.add_argument('--search-updates',type=int,default=64)
    ap.add_argument('--fit-updates',type=int,default=16000);ap.add_argument('--lr',type=float,default=.00015)
    ap.add_argument('--uniform-loss',action='store_true')
    ap.add_argument('--collect-depth',type=int,default=2);ap.add_argument('--skip-factorial',action='store_true')
    ap.add_argument('--choose-best-depth4-from',default='')
    main(ap.parse_args())
