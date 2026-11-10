"""Bounded neural-leaf, sampled depth-two block learning with exact evaluation."""
import argparse,copy,gc,json,math,os,sys,time,traceback,subprocess
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F
from scripts.pbs18_core import Tree,game18
from scripts.pbs18_value_v2 import load_value_model
from scripts.pbs18_block_learning import collect,split_mask
from scripts.pbs18_search_audit import block_policy
from scripts.pbs18_hidden import realization_contribution
from scripts.run_pbs18_iterative import save


def save_model(path,net,**metadata):
    save(path,dict(model={k:v.detach().cpu().clone() for k,v in net.state_dict().items()},
                   architecture='features_v2',width=net.width,rich=net.rich,**metadata))


def fit(net,rows,a,folder,log):
    """Replay targets from frozen searches; no terminal supervision generated."""
    data={k:torch.cat([r[k] for r in rows]) for k in rows[0]}
    validation=split_mask(data);train=~validation
    if not bool(validation.any()):raise RuntimeError('No held-out PBS groups')
    start=time.perf_counter();z={k:v.cuda() for k,v in data.items()}
    with torch.no_grad():features=tuple(f.detach() for f in net.features(z['last'],z['x'],z['y'],z['actor']))
    train_ids=train.nonzero().flatten().cuda();valid_ids=validation.nonzero().flatten().cuda()
    # Preserve the initial-root visit frequency without repeating its solve.
    weights=z['count'][train_ids].clone()
    fresh_start=len(data['last'])-len(rows[-1]['last'])
    fresh=train_ids>=fresh_start
    if len(rows)>1 and bool(fresh.any()) and bool((~fresh).any()):
        weights[fresh]*=.5/weights[fresh].sum();weights[~fresh]*=.5/weights[~fresh].sum()
    ids=train_ids[torch.multinomial(weights,a.fit_steps*a.fit_batch,replacement=True)].reshape(a.fit_steps,a.fit_batch)
    optimizer=torch.optim.Adam(net.parameters(),lr=a.lr)
    @torch.no_grad()
    def validation_score():
        total=0.;mass=0.
        for ix in valid_ids.split(4096):
            pred=net.from_features(*(f[ix] for f in features))
            error=sum((pred[s]-z[f'v{s}'][ix]).square().mean(1) for s in (0,1))/2
            total+=float((error*z['count'][ix]).sum());mass+=float(z['count'][ix].sum())
        return math.sqrt(total/mass)
    best=validation_score();best_state=copy.deepcopy(net.state_dict());best_step=0
    log(kind='fit_start',rows=len(data['last']),train_rows=len(train_ids),validation_groups_rows=len(valid_ids),initial_rmse=best)
    net.train()
    for step,ix in enumerate(ids,1):
        for group in optimizer.param_groups:group['lr']=a.lr*(.2+.8*(1+math.cos(math.pi*step/a.fit_steps))/2)
        pred=net.from_features(*(f[ix] for f in features))
        loss=sum(F.smooth_l1_loss(pred[s],z[f'v{s}'][ix],beta=.1) for s in (0,1))/2
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5);optimizer.step()
        if step%500==0 or step==a.fit_steps:
            score=validation_score()
            if score<best:best=score;best_step=step;best_state=copy.deepcopy(net.state_dict())
            log(kind='fit_progress',step=step,total=a.fit_steps,loss=float(loss.detach()),validation_rmse=score,best_rmse=best,seconds=time.perf_counter()-start)
    net.load_state_dict(best_state);net.eval()
    save(folder/'optimizer_last.pt',dict(optimizer=optimizer.state_dict(),note='Last fit optimizer; selected model may be earlier',step=a.fit_steps))
    report=dict(seconds=time.perf_counter()-start,selected_fit_step=best_step,validation_rmse=best)
    save_model(folder/'model.pt',net,fit=report)
    return report


@torch.no_grad()
def evaluate(net,d,t,a,folder,log,seeds=None):
    seeds=seeds or a.eval_seeds;start=time.perf_counter();tree=Tree(d,t,-1,0)
    total=torch.zeros_like(tree.uniform);scores=[]
    for begin in range(0,seeds,a.seed_batch):
        n=min(a.seed_batch,seeds-begin);root=d.new_full((n,tree.h),1/tree.h)
        log(kind='evaluation_seed_batch',seeds_done=begin,total=seeds)
        pi=block_policy(tree,net,root,root,updates=a.updates,depth=2,exact_tail=0,
                        terminal_average=False,mode='sample',action_smoothing=0,
                        seed=9731+1009*begin,batch=a.search_batch,max_local_nodes=a.node_budget)
        contribution=realization_contribution(tree,pi)
        for index in range(n):total.add_(contribution[index:index+1])
        mixed=tree.normalize_strategy(total);one=root[:1];ev=tree.evaluate(mixed,one,one)
        score=dict(seeds=begin+n,seconds=time.perf_counter()-start,
                   **{k:float(ev[k][0]) for k in ('gap_percent','p1_win','p2_win')})
        scores.append(score);log(kind='evaluation_progress',**score)
        (folder/'seed_scores.json').write_text(json.dumps(scores,indent=2))
        del pi,contribution
    save(folder/'policy.pt',dict(policy=mixed.cpu(),result=scores[-1]))
    return scores[-1]


def main(a):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    def log(**z):
        z=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**z);print(json.dumps(z),flush=True)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(z)+'\n')
        tmp=out/'status.tmp';tmp.write_text(json.dumps(z,indent=2));tmp.replace(out/'status.json')
    log(kind='configuration',config=vars(a),exact_tail=0,terminal_average=False,action_smoothing=0,
        targets='linearly weighted post-update root hand values',initialization='existing supervised rich model')
    d,t,c=game18('cuda');net=load_value_model(a.model,d,t,c);history=[];replay=[]
    for rnd in range(a.rounds+1):
        folder=out/f'round{rnd:02d}';folder.mkdir(exist_ok=True)
        completed=folder/'summary.json'
        if completed.exists():
            row=json.loads(completed.read_text());history.append(row);net=load_value_model(folder/'model.pt',d,t,c)
            if rnd:replay.append(torch.load(folder/'targets.pt',weights_only=True))
            replay=replay[-a.replay_rounds:];continue
        torch.manual_seed(a.seed+1009*rnd);start=time.perf_counter();row=dict(round=rnd)
        if rnd:
            targets=folder/'targets.pt'
            if targets.exists():
                data=torch.load(targets,weights_only=True);collection=json.loads((folder/'collection.json').read_text())
            else:
                data,collection=collect(net,d,t,episodes=a.episodes,updates=a.updates,
                    batch=a.search_batch,node_budget=a.node_budget,exploration=a.exploration,
                    log=lambda **kw:log(round=rnd,**kw))
                save(targets,data);(folder/'collection.json').write_text(json.dumps(collection,indent=2))
            log(kind='target_statistics',round=rnd,max_abs_value=max(float(data[k].abs().max()) for k in ('v0','v1')),
                by_last={str(int(k)):int((data['last']==k).sum()) for k in data['last'].unique()})
            replay.append(data);replay=replay[-a.replay_rounds:];row['collection']=collection
            if (folder/'model.pt').exists():
                net=load_value_model(folder/'model.pt',d,t,c);row['fit']='resumed saved fit'
            else:row['fit']=fit(net,replay,a,folder,lambda **kw:log(round=rnd,**kw))
        else:save_model(folder/'model.pt',net,source=a.model)
        gc.collect();torch.cuda.empty_cache()
        if not a.no_round_eval:
            torch.manual_seed(9731)
            row['evaluation']=evaluate(net,d,t,a,folder,lambda **kw:log(round=rnd,**kw))
        else:
            log(kind='evaluation_skipped',round=rnd,reason='Final checkpoint evaluation only')
        row['seconds']=time.perf_counter()-start;history.append(row)
        completed.write_text(json.dumps(row,indent=2));(out/'summary.json').write_text(json.dumps(history,indent=2))
        log(kind='round_complete',**row)
        if not a.skip_report:
            subprocess.run([sys.executable,'scripts/report_pbs18_block_learning.py','--out',str(out)],check=True)
    # Preserve previous final evaluations when extending the training history.
    selected=history[-1] if a.final_selection=='last' else min(
        (z for z in history if 'evaluation' in z),key=lambda z:z['evaluation']['gap_percent'])
    chosen=out/f"round{selected['round']:02d}"
    final=out/a.final_subdir;final.mkdir(exist_ok=True)
    if (final/'summary.json').exists():
        prior=json.loads((final/'summary.json').read_text())
        if prior['source']!=str(chosen):
            raise RuntimeError('Final destination belongs to another checkpoint; choose a new --final-subdir')
    if not (final/'independent.json').exists():
        net=load_value_model(chosen/'model.pt',d,t,c);save_model(final/'model.pt',net,source=str(chosen))
        score=evaluate(net,d,t,a,final,lambda **kw:log(stage='final',**kw),seeds=a.final_seeds)
        (final/'summary.json').write_text(json.dumps(dict(source=str(chosen),evaluation=score),indent=2))
        subprocess.run([sys.executable,'scripts/verify_pbs18_policy_numpy.py','--policy',str(final/'policy.pt'),
                        '--out',str(final/'independent.json')],check=True)
    if not a.skip_report:
        subprocess.run([sys.executable,'scripts/report_pbs18_block_learning.py','--out',str(out)],check=True)
    log(kind='complete',selected_round=selected['round'],selection=a.final_selection,rounds=a.rounds)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs18_20261104/block_learning')
    p.add_argument('--model',default='artifacts/pbs18_20261103/capacity_rich/model.pt')
    p.add_argument('--rounds',type=int,default=6);p.add_argument('--episodes',type=int,default=16384)
    p.add_argument('--updates',type=int,default=256);p.add_argument('--exploration',type=float,default=.25)
    p.add_argument('--search-batch',type=int,default=2048);p.add_argument('--node-budget',type=int,default=300000)
    p.add_argument('--fit-steps',type=int,default=2000);p.add_argument('--fit-batch',type=int,default=1024)
    p.add_argument('--lr',type=float,default=.00015);p.add_argument('--replay-rounds',type=int,default=4)
    p.add_argument('--eval-seeds',type=int,default=32);p.add_argument('--seed-batch',type=int,default=8)
    p.add_argument('--final-seeds',type=int,default=128);p.add_argument('--seed',type=int,default=20261104)
    p.add_argument('--skip-report',action='store_true',help='Smoke tests must not overwrite the main experiment report')
    p.add_argument('--no-round-eval',action='store_true',help='Skip policy evaluation for newly trained rounds')
    p.add_argument('--final-selection',choices=['best','last'],default='best')
    p.add_argument('--final-subdir',default='final')
    a=p.parse_args()
    if a.no_round_eval and a.final_selection!='last':
        p.error('--no-round-eval requires --final-selection last')
    try:main(a)
    except Exception:
        folder=Path(a.out);folder.mkdir(parents=True,exist_ok=True)
        (folder/'failure.txt').write_text(traceback.format_exc());raise
