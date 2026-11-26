"""Recover suffix-only controls from saved games, without new policy search."""
import argparse
import gc
import json
import math
import statistics as st
import subprocess
import sys
import time
import numpy as np
import torch
from scripts.run_pbs_opening_precision import ROOT,OLD,OUT,load_rows_only,event
from scripts.control_pbs_leaf_study import atomic,utc
from scripts.pbs_exact_opening import ExactOpening,FrozenOpeningRows


@torch.no_grad()
def replay(record, rows, exact, boundary, control, cache):
    from scripts.pbs30_range_eval import action_marginal,condition_action
    from scripts.pbs_match_controls import action_correction
    d,t=exact.d,exact.t
    # Original play() initializes using its float32 deal normalization.
    joint=d[None]/control.original_d.sum()
    pred=d.new_full((len(d),),1/len(d))
    history=0;correction=0.
    control.generator.manual_seed(record['seed']+70000000)
    rng=np.random.default_rng(record['seed'])
    for action in record['actions']:
        if history in boundary:
            return dict(tail=True,suffix_controlled=record['controlled']-correction,
                        prefix_control=correction,history=history)
        actor=history.bit_count()%2;last=history.bit_length()-1
        if history not in cache:
            if actor==exact.seat:
                p=rows.rows([history]).float()
            elif history.bit_count()//2<exact.prefix or last==exact.k-1:
                p=d.new_zeros(1,exact.h,exact.k+1).float()
                p[:,:,0 if last==exact.k-1 else last+2]=1
            else:
                p,_=exact.d1([history],pred[None]);p=p.float()
            cache[history]=p
        p=cache[history]
        actual=p.transpose(1,2)
        prob=action_marginal(joint,actual,actor)
        prob/=prob.sum(1,keepdim=True)
        sampled=min(int(np.searchsorted(prob[0].cpu().numpy().cumsum(),rng.random())),exact.k)
        assert sampled==action,('Public trajectory replay mismatch',history,sampled,action)
        columns=torch.arange(exact.k+1,device=d.device)[None]
        legal=columns>last+1;legal[:,0]=last>=0
        if actor!=exact.seat and history.bit_count()//2<exact.prefix:
            values=d.new_zeros(1,exact.k+1,1)
        else:
            values=control.baselines([history],joint,actual,prob,columns,legal,
                torch.tensor([last],device=d.device),actor,torch.tensor([exact.seat],device=d.device))
        correction+=float(action_correction(prob,values,torch.tensor([action],device=d.device))[0,0])
        joint=condition_action(joint,actual[:,action].double(),actor)
        if not action:
            wins=t[:,:,last] if actor==1 else 1-t[:,:,last]
            p1=float((joint[0]*wins).sum());score=p1 if exact.seat==0 else 1-p1
            assert abs(score-record['score'])<2e-10
            assert abs(score+correction-record['controlled'])<2e-8,('Control replay mismatch',record['index'],score+correction,record['controlled'])
            return dict(tail=False,replay_error=score+correction-record['controlled'])
        if actor==exact.seat:
            norm=p[0].double();norm/=norm.sum(-1,keepdim=True)
            pred*=norm[:,action];pred/=pred.sum()
        history|=1<<(action-1)
    raise AssertionError('Saved game did not terminate')


@torch.no_grad()
def run(a):
    from scripts.run_pbs_five_search import setup
    from scripts.pbs55_runtime import Opponent55
    from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    d,t,c,net=setup()
    event(stage='loading_rows_only_for_control_replay')
    began=time.perf_counter();plan=load_rows_only(OLD/f'opening_{a.updates}')
    load_seconds=time.perf_counter()-began
    controls=HybridRolloutControls(Opponent55(ROOT/'artifacts/reference_hybrid152k/average_policy'),
        t,counts=(256,),seed=2026112400,inference_rows=16384)
    controls.original_d=d
    results=[]
    for seat in a.seats:
        rows=FrozenOpeningRows(plan,seat,d.device)
        for prefix in a.prefixes:
            info=json.loads((OUT/f'integrated_{a.updates}_p{seat+1}_n{prefix}.json').read_text())
            destination=OUT/f'controls_{a.updates}_p{seat+1}_n{prefix}.json'
            if destination.exists():
                result=json.loads(destination.read_text())['result']
                results.append(result);event(stage='control_panel_reused',**result)
                continue
            exact=ExactOpening(rows,d,t,seat,prefix)
            check=exact.integrate()
            assert abs(check['win_contribution']-info['win_contribution'])<1e-10
            assert abs(check['tail_mass']-info['tail_mass'])<1e-10
            boundary={r.history for r in exact.frontier}
            exact.frontier.clear()
            cache={};values=[];verified=0;max_error=0.
            records=[json.loads(p.read_text()) for p in sorted((OLD/f'eval_{a.updates}/n{prefix}/records').glob(f'p{seat+1}_*.json'))]
            began=time.perf_counter()
            saved=[]
            for i,record in enumerate(records):
                r=replay(record,rows,exact,boundary,controls,cache)
                saved.append(dict(index=record['index'],seed=record['seed'],**r))
                if r['tail']:values.append(r['suffix_controlled'])
                else:verified+=1;max_error=max(max_error,abs(r['replay_error']))
                if (i+1)%32==0:event(stage='replaying_controls',seat=seat,prefix=prefix,completed=i+1,
                    requested=len(records),tail_games=len(values),seconds=time.perf_counter()-began)
            q=info['tail_mass'];mean=info['win_contribution']+q*st.mean(values)
            half=1.96*q*math.sqrt(st.variance(values)/len(values)) if len(values)>1 else None
            before=info['old_score'];oldhalf=(before['ci95'][1]-before['ci95'][0])/2
            result=dict(updates=a.updates,seat=seat,prefix=prefix,tail_games=len(values),tail_mass=q,
                win_percent=100*mean,ci95=None if half is None else [100*(mean-half),100*(mean+half)],
                half_pp=None if half is None else 100*half,old_half_pp=oldhalf,
                old_score=before,inside_games_verified=verified,max_replay_error=max_error,
                replay_seconds=time.perf_counter()-began,load_seconds=load_seconds,
                n_for_half_pp_025=None if half is None else math.ceil(len(values)*(100*half/.25)**2))
            atomic(destination,dict(result=result,records=saved))
            results.append(result);event(stage='control_panel_complete',**result)
            del exact,cache
            gc.collect();torch.cuda.empty_cache()
        del rows
        gc.collect();torch.cuda.empty_cache()
    atomic(OUT/'controlled_summary.json',dict(utc=utc(),results=results))
    event(stage='control_replay_complete',panels=len(results))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--updates',type=int,default=8192)
    p.add_argument('--seats',type=int,nargs='+',default=[1,0])
    p.add_argument('--prefixes',type=int,nargs='+',default=[0,1,2])
    p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        with (OUT/'control_replay.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u','-m','scripts.replay_pbs_opening_controls',
                *[v for v in sys.argv[1:] if v!='--launch']],cwd=ROOT,stdin=subprocess.DEVNULL,
                stdout=f,stderr=f,start_new_session=True)
        atomic(OUT/'control_launch.json',dict(pid=child.pid,utc=utc()));print(child.pid)
    else:run(a)
