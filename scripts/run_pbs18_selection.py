"""Finite edge-selection screen, exactly scored, with saved growth schedules."""
import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import time
import traceback
import torch
from scripts.pbs18_core import game18
from scripts.pbs18_persistent import ExactCompletion, engine, grow, save_checkpoint, uniform_suffix_model
from scripts.pbs18_selection import selection_scores, choose
from scripts.pbs_gsg_search import GSGTree
from scripts.run_pbs18_persistent import atomic, sync


@torch.no_grad()
def main(a):
    torch.set_num_threads(4)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if (out/'results.json').exists():raise RuntimeError('Use a fresh output directory')
    d,t,_=game18(a.device);net,_=uniform_suffix_model(d,t)
    exact=ExactCompletion(d,t);rows=[];began=time.perf_counter()
    def event(stage,**kw):
        row=dict(utc=datetime.now(timezone.utc).isoformat(),stage=stage,**kw)
        atomic(out/'status.json',row)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    def record(e,run,phase,work,times):
        sync(d);tic=time.perf_counter();result=exact.score(e);sync(d)
        score_seconds=time.perf_counter()-tic
        _,_,v,br=e.inspect();z=(e.base[0]*(e.base[1]@d.T)).sum()
        surrogate=50*sum((br[s][:,0]*e.base[s]).sum()/z for s in (0,1))
        row=dict(run=run,phase=phase,edges=e.tree.e,edge_updates=work,
                 surrogate_gap_percent=float(surrogate),evaluation_seconds=score_seconds,
                 **times,**result)
        rows.append(row);atomic(out/'results.json',dict(manifest=vars(a),rows=rows))
        event('scored',**row)
    for budget in a.budgets:
        for rule in a.rules:
            run=f'{rule}_b{budget}_s{a.selection_updates}'
            folder=out/run;folder.mkdir(exist_ok=True)
            tic=time.perf_counter();e=engine(d,t,net,graph=True);sync(d)
            times=dict(solve_seconds=0.,selection_seconds=0.,setup_seconds=time.perf_counter()-tic)
            ext=[];work=0;initial=e.tree.e;schedule=[]
            for stage in range(a.stages):
                tic=time.perf_counter();e.advance(a.selection_updates);sync(d)
                times['solve_seconds']+=time.perf_counter()-tic;work+=e.tree.e*a.selection_updates
                allowance=initial+(budget-initial)*(stage+1)//a.stages-e.tree.e
                tic=time.perf_counter();scores,shares=selection_scores(e,rule,exact)
                new,cost,details=choose(e.tree,scores,shares,allowance,a.max_depth);sync(d)
                times['selection_seconds']+=time.perf_counter()-tic
                schedule.append(dict(stage=stage,edges=e.tree.e,chosen=new,**details))
                ext+=new
                tic=time.perf_counter()
                # Reset averaging even when no branch fits this stage's budget.
                mode='persistent' if a.selection_average=='historical' else 'reset_average'
                e=grow(e,GSGTree(18,-1,0,d.device,2,ext),mode,graph=True);sync(d)
                times['setup_seconds']+=time.perf_counter()-tic
                event('grown',run=run,stage_index=stage,edges=e.tree.e)
            atomic(folder/'schedule.json',schedule)
            if a.selection_average=='historical':
                tic=time.perf_counter()
                e=grow(e,GSGTree(18,-1,0,d.device,2,ext),'reset_average',graph=True);sync(d)
                times['setup_seconds']+=time.perf_counter()-tic
            done=0
            for updates in a.checkpoints:
                tic=time.perf_counter();e.advance(updates-done);sync(d)
                times['solve_seconds']+=time.perf_counter()-tic;work+=e.tree.e*(updates-done);done=updates
                record(e,run,f'warm{updates}',work,times)
                save_checkpoint(folder/f'warm{updates}.pt',e,ext)
            e.close();del e;gc.collect()
            # Topology audit: a fresh solve gets the discovered tree for free.
            tic=time.perf_counter();cold=engine(d,t,net,ext,graph=True);sync(d)
            ct=dict(solve_seconds=0.,selection_seconds=0.,setup_seconds=time.perf_counter()-tic)
            tic=time.perf_counter();cold.advance(a.cold_updates);sync(d);ct['solve_seconds']=time.perf_counter()-tic
            record(cold,run,f'cold{a.cold_updates}',cold.tree.e*a.cold_updates,ct)
            save_checkpoint(folder/'cold.pt',cold,ext);cold.close();del cold;gc.collect()
            exact.cache.clear()
    event('complete',seconds=time.perf_counter()-began,rows=len(rows))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--device',default='cuda')
    p.add_argument('--budgets',type=int,nargs='+',default=[2048,4096,8192])
    p.add_argument('--rules',nargs='+',default=['reach','restricted','exact_reach','damage'])
    p.add_argument('--selection-updates',type=int,default=16);p.add_argument('--stages',type=int,default=8)
    p.add_argument('--selection-average',choices=['fresh','historical'],default='fresh')
    p.add_argument('--max-depth',type=int,default=12)
    p.add_argument('--checkpoints',type=int,nargs='+',default=[512,2048]);p.add_argument('--cold-updates',type=int,default=2048)
    a=p.parse_args()
    try:main(a)
    except Exception:
        out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
        atomic(out/'status.json',dict(stage='failed',error=traceback.format_exc()))
        raise
