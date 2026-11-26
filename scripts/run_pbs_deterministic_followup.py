"""Follow finite cache/fits with gameplay and full-opening cost checks."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse,fcntl,gc,json,subprocess,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55,Opponent55
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_deterministic_features import ActionFeatureValue
from scripts.pbs_simple_leaf_search import SimpleLeafSearch,SimplePersistentLeaf
from scripts.pbs_broad_avg import BroadAvgEngine
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.run_pbs30 import atomic_json


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);began=time.perf_counter()
    def log(**kw):
        row=dict(**kw,elapsed=time.perf_counter()-began,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'status.json',row)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    after=Path(a.after);log(kind='waiting_for_completed_fits')
    while True:
        if (after/'failed.json').exists():raise RuntimeError('Prior cache/fit failed; no dependent GPU work started.')
        status=json.loads((after/'status.json').read_text()) if (after/'status.json').exists() else {}
        if status.get('kind')=='complete':break
        time.sleep(10)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    assert Path('artifacts/pbs_strong_B_20261112/PAUSE').exists()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    d,t,c=game55('cuda');results={'games':{},'opening_timing':{}}
    def model(kind):
        if kind=='call':return HalfCallValue(d,t,c).eval()
        path=('artifacts/pbs_action_features_20261114/features_141920_selected.pt' if kind=='features' else
              'artifacts/pbs_half_baseline_fit_20261114/half_141920_selected.pt')
        state=torch.load(path,map_location='cpu',weights_only=False)
        net=(ActionFeatureValue if kind=='features' else HalfCallValue)(d,t,c).eval()
        with torch.no_grad():
            for name,p in net.named_parameters():p.copy_(state['model'][name])
        return net
    op=Opponent55(path='artifacts/reference_hybrid152k/average_policy')
    for kind,games,updates in [('call',128,512),('features',64,256)]:
        net=model(kind);search=SimpleLeafSearch(d,t,net,mode='call' if kind=='call' else 'learned',refresh=4,batches=(4,8,16),adaptive=True)
        log(kind='game_start',model=kind,games_per_seat=games,updates=updates)
        with torch.no_grad():r=evaluate_claim_order(search,op,games,lambda **kw:log(model=kind,**kw),updates=updates,seed=141925,controls=False)
        atomic_json(out/f'games_{kind}.json',r)
        results['games'][kind]={k:r[k] for k in ('seats','seconds','opening_seconds','search_queries','games_per_seat','updates')}
        atomic_json(out/'results.json',results);log(kind='game_complete',model=kind,summary=results['games'][kind])
        search.clear();del search,net;gc.collect();torch.cuda.empty_cache()
    del op;gc.collect();torch.cuda.empty_cache()
    # Both fits use the same full four-ply tree, no selective/pruned opening.
    tr=SharedMassTree(d,t,-1,0,depth=4,shared_calls=True);root=d.new_full((1,len(d)),1/len(d))
    for kind in ('half','features'):
        net=model(kind);engine=BroadAvgEngine(tr,net,1,refresh=4,graph=False,chunk=4096,stable_numerics=True)
        engine.leaf=SimplePersistentLeaf(net,tr.lasts[tr.boundary],0,chunk=4096)
        log(kind='four_ply_timing_start',model=kind,nodes=tr.n,leaves=len(tr.boundary))
        torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        with torch.no_grad():r=engine.run(root,root,16,values=True,log=lambda **kw:log(model=kind,**kw))
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        assert all(bool(torch.isfinite(v).all()) and float(v.abs().max())<1.001 for v in r['values'])
        row=dict(updates=16,seconds=elapsed,rough_512_seconds=elapsed*32,
            peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,warning='Short cold timing extrapolation, not measured long-run runtime.')
        results['opening_timing'][kind]=row;atomic_json(out/'results.json',results);log(kind='four_ply_timing_complete',model=kind,**row)
        del engine,net,r;gc.collect();torch.cuda.empty_cache()
    results['complete']=True;atomic_json(out/'results.json',results);log(kind='complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--after',required=True);p.add_argument('--detach',action='store_true');a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.detach:
        with (out/'runner.log').open('a') as f:
            proc=subprocess.Popen([sys.executable,'-u',__file__,'--out',a.out,'--after',a.after],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(pid=proc.pid)));raise SystemExit(0)
    try:main(a)
    except Exception:
        atomic_json(out/'failed.json',dict(error=traceback.format_exc()));raise
