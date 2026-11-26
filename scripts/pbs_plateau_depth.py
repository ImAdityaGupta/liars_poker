"""Finite same-model, same-PBS horizon diagnostic. No training or opening solve."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import fcntl
import gc
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55, Opponent55
from scripts.pbs_representation import make_model
from scripts.pbs55_weighted_learning import hand_weights
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_broad_avg import BroadAvgEngine
from scripts.pbs_selective_search import ForestTree, choose_extensions
from scripts.pbs_target_budget_diagnostic import solve_summary
from scripts.pbs_plateau_diagnostics import write_json
from scripts.pbs_cfr_avg_numerics import linear_cfr_avg_difference
from scripts.pbs_representation_runtime import RepresentationEngine


class StableEngine(BroadAvgEngine):
    def counterfactual(self,last,x,y,actor):
        values=self.leaf(x,y,self.phase,self.fresh)
        if not self.correcting:return values
        value=values[self.phase].reshape_as(self.previous[self.phase])
        old=self.previous[self.phase]
        effective=linear_cfr_avg_difference(value,old,self.counter)
        old.copy_(value)
        result=list(values);result[self.phase]=effective.reshape_as(values[self.phase])
        return tuple(result)


class StableCompact(RepresentationEngine):
    def leaf_values(self,ranges,need):
        if not self.correcting:return self.direct_values(ranges,need)
        p0,p1=self.averages[self.phase]
        x,y=(self.x,self.y) if self.a==0 else (self.y,self.x)
        xx=(x[:,None]*p0[:,1:])[:,self.ni].reshape(-1,self.h)
        yy=(y[:,None]*p1[:,self.ni,self.nj]).reshape(-1,self.h)
        value=self.direct_values((xx,yy) if self.a==0 else (yy,xx),self.phase)
        result=tuple(linear_cfr_avg_difference(v,old,self.counter) for v,old in zip(value,self.previous[self.phase]))
        for old,v in zip(self.previous[self.phase],value):old.copy_(v)
        return result


@torch.no_grad()
def main(a):
    out=Path(a.out)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert Path(a.source,'PAUSE').exists()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True);torch.manual_seed(8111493)
    package=torch.load(out/'panel.pt',map_location='cpu',weights_only=False)
    old=json.loads((out/'solver_results.json').read_text())
    data=package['data'];d,t,c=game55('cuda')
    net=make_model(d,t,c,package['model_config'],package['model']).eval()
    proposal=Opponent55(path=package['config']['opponent'])
    start=time.perf_counter();results=[]
    prefix='depth_prod' if a.production_check else 'depth'
    def log(**kw):
        event=dict(**kw,seconds=time.perf_counter()-start)
        write_json(out/(prefix+'_status.json'),event)
        print(json.dumps(event),flush=True)
    for gi in (3,4,5):
        if time.perf_counter()-start>=a.max_seconds:break
        group=old['groups'][gi];rows=group['rows'][::2]
        last=group['group']['last'];actor=group['group']['actor']
        x,y=data['x'][rows].cuda(),data['y'][rows].cuda()
        histories=[int(lo)|(int(hi)<<62) for lo,hi in zip(data['history_lo'][rows],data['history_hi'][rows])]
        selected,_=choose_extensions(d,last,actor,x,y,histories,proposal,t.shape[-1])
        weight=torch.stack(hand_weights(d,x,y),1).cpu()
        post=torch.stack(hand_weights(d,x,y,floor=0),1).cpu()
        prediction=torch.stack(net.nonterminal(data['last'][rows].cuda(),x,y,actor),1).cpu()
        labels=torch.stack((data['v0'][rows],data['v1'][rows]),1)
        answers={};timings={};nodes={}
        settings=([('complete2_fast',2,2048),('selective4_512',0,512)] if a.production_check else
                  [('complete2',2,2048),('selective4',0,2048),('complete4_512',4,512),('complete4_2048',4,2048)])
        for tag,depth,updates in settings:
            if time.perf_counter()-start>=a.max_seconds and len(answers)>=2:break
            tree=(ForestTree(d,t,last,actor,histories,selected) if depth==0 else
                  SharedMassTree(d,t,last,actor,depth=depth,shared_calls=True))
            tick=time.perf_counter();nodes[tag]=tree.n
            log(kind='start',last=last,tag=tag,nodes=tree.n,roots=len(rows))
            fast=a.production_check and depth==2
            engine=(StableCompact(tree,net,len(rows),refresh=1,graph=True) if fast else
                    StableEngine(tree,net,1 if depth==0 else len(rows),refresh=1,graph=True,chunk=16384))
            if depth:
                answer=solve_summary(engine,x,y,updates,not fast)
            else:
                got=engine.run(x[None],y[None],updates,values=True,
                    draws=torch.full((1,len(rows)),updates,device=x.device,dtype=torch.long))
                average=tree.normalize_strategy(engine.sums[0])
                reach=tree.reaches(average,x[None],y[None])
                engine.correcting=False;engine.fresh=True;engine.phase=0
                leaves=tree.leaves(reach,engine) if len(tree.boundary) else None
                _,q=engine.backup_seat(average,reach,actor,None if leaves is None else leaves[actor])
                edges=tree.levels[0]['edges'];p=average[:,edges].reshape(len(rows),-1,len(d))
                mass=y@d.T if actor==0 else x@d
                rq=q[:,edges].reshape_as(p)/mass[:,None].clamp_min(1e-30)
                answer=dict(values=torch.stack([v[0] for v in got['values']],1).cpu(),
                    policy=p.cpu(),q=rq.cpu(),actions=tree.column[edges].reshape(len(rows),-1)[0].cpu())
                torch.testing.assert_close((p*rq).sum(1),got['values'][actor][0],atol=2e-5,rtol=2e-4)
                del got,average,reach,leaves,q,p,rq
            answers[tag]=answer;torch.cuda.synchronize();timings[tag]=time.perf_counter()-tick
            torch.save(dict(answer=answer,rows=rows,updates=updates,depth=depth),out/f'depth_g{gi}_{tag}.pt')
            log(kind='complete',last=last,tag=tag,duration=timings[tag])
            del engine,tree;gc.collect();torch.cuda.empty_cache()
        reference=(torch.load(out/f'depth_g{gi}_complete4_2048.pt',map_location='cpu',weights_only=False)['answer']
                   if a.production_check else answers.get('complete4_2048',list(answers.values())[-1]))
        metrics={}
        for tag,v in answers.items():
            delta=v['policy']-reference['policy']
            def error(a,b):return (((a-b).square()*weight).sum((1,2))/2).sqrt().tolist()
            metrics[tag]=dict(prediction_rmse=error(prediction,v['values']),old_label_rmse=error(labels,v['values']),
                reference_rmse=error(v['values'],reference['values']),
                root_tv=(delta.abs().sum(1)*post[:,actor]).sum(1).div(2).tolist(),
                common_q_delta=((delta*reference['q']).sum(1)*post[:,actor]).sum(1).tolist())
        results.append(dict(last=last,actor=actor,rows=rows,metrics=metrics,timings=timings,nodes=nodes))
        write_json(out/(prefix+'_results.json'),dict(groups=results,seconds=time.perf_counter()-start,complete=False))
    write_json(out/(prefix+'_results.json'),dict(groups=results,seconds=time.perf_counter()-start,
        complete=len(results)==3 and (a.production_check or all('complete4_2048' in r['metrics'] for r in results)),
        caveat='Same frozen B12 network; all leaf actors unchanged. Complete4 is a deeper approximate teacher, not an oracle or playing-strength result.'))
    log(kind='finished')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True)
    p.add_argument('--production-check',action='store_true')
    p.add_argument('--max-seconds',type=float,default=900);main(p.parse_args())
