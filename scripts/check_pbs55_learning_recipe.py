"""Finite self-play-only optimisation gate before the 12h learning run."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,time,json,copy,gc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_compact_runtime import SharedCompactValue
from scripts.pbs55_mixed_collection import BatchedSearch,collect,deepen_targets
from scripts.pbs55_weighted_learning import fit_weighted
from scripts.run_pbs30 import atomic_json,save


def main():
    import fcntl
    out=Path('artifacts/pbs55_learning_20261107');out.mkdir(parents=True,exist_ok=True)
    source=Path('artifacts/pbs55_20261105/main')
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);assert (source/'PAUSE').exists()
        torch.set_num_threads(1);torch.manual_seed(570731)
        torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('high')
        def log(**kw):
            record=dict(**kw,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
            print(json.dumps(record),flush=True)
            with (out/'pilot_events.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
            atomic_json(out/'pilot_status.json',record)
        d,t,c=game55('cuda');net=SharedCompactValue(d,t,c).to(d.device).eval()
        net.load_state_dict(torch.load('artifacts/pbs55_speed_20261107/compact616.pt',map_location='cpu',weights_only=True)['model'])
        initial=copy.deepcopy(net.state_dict());search=BatchedSearch(d,t,net,batches=(16,32,64))
        log(kind='pilot_collection_start',episodes=256,updates=1024,strong_updates=2048)
        fresh,col=collect(search,256,1024,log,strong_updates=2048);search.clear()
        deep=deepen_targets(net,search,fresh,log,max_roots=6,updates=256,budget_seconds=100)
        save(out/'pilot_targets.pt',fresh)
        replay=[torch.load(source/f'targets{r:04d}.pt',map_location='cpu',weights_only=True) for r in (57,58,59)]+[fresh]
        results=[]
        for name,loss,lr in [('weighted_huber','huber',1e-4),('weighted_mse','mse',1e-4),('weighted_huber_low_lr','huber',3e-5)]:
            net.load_state_dict(initial);opt=torch.optim.Adam(net.parameters(),lr=lr)
            torch.manual_seed(570777)
            result=fit_weighted(net,opt,replay,steps=2500,batch=1024,lr=lr,log=lambda **kw:log(candidate=name,**kw),loss_kind=loss)
            save(out/(name+'.pt'),dict(model=net.state_dict(),optimizer=opt.state_dict(),fit=result))
            results.append(dict(name=name,**result));log(kind='pilot_fit_complete',candidate=name,result=result)
        best=min(results,key=lambda r:r['rmse']['all'])
        chosen=torch.load(out/(best['name']+'.pt'),map_location='cpu',weights_only=False)
        net.load_state_dict(chosen['model']);opt=torch.optim.Adam(net.parameters(),lr=best['lr']);opt.load_state_dict(chosen['optimizer'])
        # A second, genuinely fresh collection verifies continued learning,
        # rather than accepting only a one-off change of the fitting objective.
        torch.manual_seed(571009);search.clear()
        fresh2,col2=collect(search,256,1024,log,strong_updates=2048);search.clear()
        deep2=deepen_targets(net,search,fresh2,log,max_roots=6,updates=256,budget_seconds=100)
        replay=(replay+[fresh2])[-4:]
        fit2=fit_weighted(net,opt,replay,steps=3000,lr=best['lr'],log=log,loss_kind=best['loss_kind'])
        summary=dict(collections=[col,col2],teachers=[deep,deep2],fits=results,selected=best,second_fit=fit2,
            passed=bool(best['accepted'] and fit2['accepted']),no_hybrid_in_training=True)
        save(out/'pilot_resume.pt',dict(model=net.state_dict(),optimizer=opt.state_dict(),replay=replay,recipe=summary))
        save(out/'pilot_targets_second.pt',fresh2)
        atomic_json(out/'pilot_summary.json',summary);log(kind='pilot_complete',summary=summary)


if __name__=='__main__':main()
