"""Numerical equivalence and same-workload GPU timing; no production mutations."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,gc,json,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs18_core import Tree,ValueNet,game18
from scripts.pbs18_terminal_gpu import solve_terminal
from scripts.run_pbs18_iterative import broad_ranges

def main(a):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    d,t,c=game18('cuda');rows=[]
    out=Path('artifacts/pbs18_20261103/fused_profile');out.mkdir(exist_ok=True)
    def log(row):
        rows.append(row);print(json.dumps(row),flush=True)
        (out/(a.mode+'.json')).write_text(json.dumps(rows,indent=2))
    if a.mode=='search':
        from scripts.run_pbs18_iterative import evaluate_and_collect
        source=Path('artifacts/pbs18_20261103/iterative');config=json.loads((source/'config.json').read_text())
        opts=argparse.Namespace(**config);opts.eval_seeds=1
        state=torch.load(source/'round02/model.pt',map_location='cuda',weights_only=True)
        net=ValueNet(d,t,c,width=opts.width,residual=True).cuda();net.load_state_dict(state['model']);net.eval()
        (out/'search/round02').mkdir(parents=True,exist_ok=True)
        start=time.perf_counter();evaluate_and_collect(net,opts,out/'search',2,d,t)
        result=json.loads((out/'search/round02/evaluation.json').read_text())[0]
        previous=json.loads((source/'round02/evaluation.json').read_text())[0]
        for key in ('gap_percent','p1_win','p2_win'):assert abs(result[key]-previous[key])<.0001,(key,result,previous)
        log(dict(kind='whole_policy_replay',new=result,old=previous,wall_seconds=time.perf_counter()-start))
    elif a.mode in ('actual','sparse'):
        from scripts.run_pbs18_iterative import labels
        opts=argparse.Namespace(teacher_updates=256,teacher_max=16384,teacher_node_budget=16777216,teacher_tolerance=.02)
        request=torch.load('artifacts/pbs18_20261103/iterative/requests03.pt',weights_only=False)
        for last,actor in ((0,1),(1,0),(1,1)):
            x,y=request[(last,actor)];keep=(x>0).all(1)&(y>0).all(1)
            if a.mode=='sparse':keep=~keep
            x=x[keep][:12].cuda();y=y[keep][:12].cuda();tree=Tree(d,t,last,actor)
            os.environ['PBS_TERMINAL_BACKEND']='reference';start=time.perf_counter()
            old=labels(tree,x,y,opts,out,'reference_actual');old_seconds=time.perf_counter()-start
            os.environ['PBS_TERMINAL_BACKEND']='fused';start=time.perf_counter()
            new=labels(tree,x,y,opts,out,'fused_actual');new_seconds=time.perf_counter()-start
            diff=[(new['v'+str(s)]-old['v'+str(s)]).abs() for s in (0,1)]
            m=[x*(y@d.T),y*(x@d)];m=[(v/v.sum(1,keepdim=True)).cpu() for v in m]
            weighted=sum((diff[s]*m[s]).sum(1) for s in (0,1))/2
            log(dict(last=last,actor=actor,target_max_diff=[float(z.max()) for z in diff],
                     weighted_mean_abs_diff=float(weighted.mean()),reference_seconds=old_seconds,fused_seconds=new_seconds,
                     min_range=float(torch.minimum(x.min(),y.min())),
                     reference_gap_max=float(old['gap'].max()),fused_gap_max=float(new['gap'].max())))
            assert float(old['gap'].max())<=.020001 and float(new['gap'].max())<=.020001
            # Values compared after independent convergence, not unconverged iterates.
            assert float(weighted.max())<.002
            del tree,old,new;gc.collect();torch.cuda.empty_cache()
    elif a.mode=='debug':
        for actor in (0,1):
            tree=Tree(d,t,11,actor);x,y=broad_ranges(5,221+actor);x=x.cuda();y=y.cuda()
            for updates in (1,2,4,8,64):
                old=tree.solve(x,y,updates=updates);new=solve_terminal(tree,x,y,updates=updates)
                log(dict(actor=actor,updates=updates,x=x.tolist(),
                         value_diff=[(new['values'][s]-old['values'][s]).abs().amax(1).tolist() for s in (0,1)],
                         br_diff=[(new['br_values'][s]-old['br_values'][s]).abs().amax(1).tolist() for s in (0,1)],
                         gaps_old=old['gap_percent'].tolist(),gaps_new=new['gap_percent'].tolist(),
                         policy_diff=(new['policy']-old['policy']).abs().amax((1,2)).tolist()))
    elif a.mode=='check':
        for last in (17,15,11,6):
            for actor in (0,1):
                tree=Tree(d,t,last,actor);x,y=broad_ranges(5,210+last+actor)
                # Full-support equivalence: sparse/off-support targets can be
                # non-unique under arithmetic-dependent equilibrium tie breaking.
                x=((x+.001)/(x+.001).sum(1,keepdim=True)).cuda()
                y=((y+.001)/(y+.001).sum(1,keepdim=True)).cuda()
                old=tree.solve(x,y,updates=64)
                new=solve_terminal(tree,x,y,updates=64)
                diff=float((new['policy']-old['policy']).abs().max())
                for s in (0,1):
                    torch.testing.assert_close(new['values'][s],old['values'][s],atol=2e-5,rtol=2e-4)
                    torch.testing.assert_close(new['br_values'][s],old['br_values'][s],atol=2e-5,rtol=2e-4)
                torch.testing.assert_close(new['gap_percent'],old['gap_percent'],atol=.002,rtol=.002)
                log(dict(kind='equivalence',last=last,actor=actor,max_policy_diff=diff,
                    max_gap_diff=float((new['gap_percent']-old['gap_percent']).abs().max())))
                del tree,old,new;gc.collect();torch.cuda.empty_cache()
    else:
        for last,batches in ((0,(32,64,128,256,512)),(6,(256,1024,4096))):
            tree=Tree(d,t,last,1)
            for batch in batches:
                for backend in (('reference','fused') if batch in (128,1024) else ('fused',)):
                    x,y=broad_ranges(batch,532+last);x=x.cuda();y=y.cuda();profile={}
                    torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                    try:
                        result=tree.solve(x,y,updates=64) if backend=='reference' else solve_terminal(tree,x,y,updates=64,profile=profile)
                        torch.cuda.synchronize()
                        log(dict(kind='timing',last=last,batch=batch,backend=backend,seconds=time.perf_counter()-start,
                            peak_gib=torch.cuda.max_memory_allocated()/2**30,gap_mean=float(result['gap_percent'].mean()),**profile))
                        del result
                    except torch.OutOfMemoryError:
                        log(dict(kind='oom',last=last,batch=batch,backend=backend));break
                    gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['check','sweep','debug','actual','sparse','search']);main(p.parse_args())
