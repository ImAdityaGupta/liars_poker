"""Resumable timed PBS30 learning and independent-randomness attacker evaluations."""
import os,sys,json,time,traceback,gc,argparse
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs30_runtime import game30,new_model,Search
from scripts.pbs30_training import collect,fit
from scripts.pbs30_evaluation import evaluate


def atomic_json(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)


def save(path,data):
    tmp=path.with_suffix('.tmp');torch.save(data,tmp);tmp.replace(path)


def main(a):
    torch.set_num_threads(1);torch.manual_seed(a.seed);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    active=dict(round=0,training_seconds=0.,targets=0)
    def log(**z):
        event={**active,**z,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
        print(json.dumps(event),flush=True)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        atomic_json(out/'status.json',event)
    tuning=Path(a.tuning)
    selected=json.loads(tuning.read_text())['selected'] if tuning.exists() else dict(precision='highest',leaf_budget=8192)
    torch.set_float32_matmul_precision(selected['precision'])
    d,t,c=game30('cuda');net=new_model(d,t,c);net.chunk=selected.get('inference_chunk',8192)
    optimizer=torch.optim.Adam(net.parameters(),lr=a.lr)
    replay=[];history=[];evaluations=[];next_eval=1800.;start_round=1;checkpoint=out/'checkpoint.pt'
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cuda',weights_only=False);net.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        history=state['history'];evaluations=state['evaluations'];active.update(state['active']);next_eval=state['next_eval'];start_round=active['round']+1
        replay=[{k:v.cpu() for k,v in row.items()} for row in state['replay']]
        torch.set_rng_state(state['rng_cpu'].cpu());torch.cuda.set_rng_state(state['rng_cuda'].cpu())
    search=Search(d,t,net,leaf_budget=selected['leaf_budget'])
    atomic_json(out/'config.json',{**vars(a),'tuning':selected,'initialization':'zero output; no oracle or blueprint',
                                'optimizer':'persistent Adam, paired model/moments validation selection'})
    log(kind='start',configuration=vars(a),tuning=selected)
    def persist():
        save(checkpoint,dict(model=net.state_dict(),optimizer=optimizer.state_dict(),history=history,evaluations=evaluations,
                            active=active,replay=replay,next_eval=next_eval,rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state()))
        atomic_json(out/'summary.json',dict(training=history,evaluations=evaluations,active=active))
    def assess(round_id,updates,particles,games,seconds,label,opponent='d1'):
        search.clear();result=evaluate(search,updates,particles,games,seconds,log,seed=a.seed+90000,batch=a.eval_batch,opponent=opponent)
        record=dict(round=round_id,training_seconds=active['training_seconds'],label=label,**result)
        evaluations.append(record);atomic_json(out/f'evaluation_{len(evaluations):03d}.json',record)
        log(kind='evaluation_complete',**record);persist();search.clear()
    if not history and not evaluations:
        save(out/'round0000.pt',dict(model=net.state_dict(),width=net.width))
        assess(0,a.updates,a.particles,min(128,a.eval_games),min(120,a.eval_seconds),'initial')
    for rnd in range(start_round,a.max_rounds+1):
        if active['training_seconds']>=a.training_hours*3600:break
        if (out/'PAUSE').exists():log(kind='paused');persist();return
        if __import__('shutil').disk_usage(out).free<8*2**30:log(kind='disk_guard');persist();return
        active['round']=rnd;search.clear();torch.manual_seed(a.seed+1009*rnd);started=time.perf_counter()
        data,collection=collect(search,a.episodes,a.updates,log);search.clear()
        replay.append(data);replay=replay[-4:]
        fitted=fit(net,optimizer,replay,a.fit_steps,a.fit_batch,a.lr,log)
        elapsed=time.perf_counter()-started;active['training_seconds']+=elapsed;active['targets']+=collection['targets']
        record=dict(round=rnd,training_seconds=active['training_seconds'],cumulative_targets=active['targets'],collection=collection,fit=fitted)
        history.append(record);save(out/f'round{rnd:04d}.pt',dict(model=net.state_dict(),width=net.width,round=rnd))
        save(out/f'targets{rnd:04d}.pt',data);persist();log(kind='round_complete',**record)
        if active['training_seconds']>=next_eval:
            assess(rnd,a.updates,a.particles,a.eval_games,a.eval_seconds,'learning')
            if a.reference:
                assess(rnd,a.updates,1,a.eval_games,180,'historical_30','path:'+a.reference)
            next_eval=next_eval*2 if next_eval<14400 else next_eval+7200;persist()
    final=active['round'];log(kind='final_evaluation_start')
    assess(final,a.updates,a.particles,a.final_games,a.final_eval_seconds,'final')
    if a.reference:assess(final,a.updates,1,a.final_games,300,'historical_30_final','path:'+a.reference)
    # Reuse the same frozen network; budgets are separate from training time.
    for updates in (256,1024):
        assess(final,updates,a.particles,a.eval_games,a.eval_seconds,f'search_{updates}')
    assess(final,a.updates,512,a.eval_games,a.eval_seconds,'attacker_512')
    log(kind='complete',rounds=final);persist()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs30_20261104/main')
    p.add_argument('--tuning',default='artifacts/pbs30_20261104/tuning.json')
    p.add_argument('--training-hours',type=float,default=6);p.add_argument('--max-rounds',type=int,default=10000)
    p.add_argument('--episodes',type=int,default=16384);p.add_argument('--updates',type=int,default=512)
    p.add_argument('--fit-steps',type=int,default=2000);p.add_argument('--fit-batch',type=int,default=1024);p.add_argument('--lr',type=float,default=.00015)
    p.add_argument('--particles',type=int,default=128);p.add_argument('--eval-games',type=int,default=2048)
    p.add_argument('--final-games',type=int,default=8192);p.add_argument('--eval-seconds',type=float,default=600)
    p.add_argument('--final-eval-seconds',type=float,default=1800);p.add_argument('--eval-batch',type=int,default=16)
    p.add_argument('--reference',default='artifacts/cfr_plus_30_5090/cfr30_5090_lr1e4_fork_0210_20261006/1110m/average_policy')
    p.add_argument('--seed',type=int,default=20261104);a=p.parse_args()
    try:main(a)
    except Exception:
        out=Path(a.out);out.mkdir(parents=True,exist_ok=True);(out/'failure.txt').write_text(traceback.format_exc())
        atomic_json(out/'status.json',dict(kind='failed',error=traceback.format_exc()));raise
