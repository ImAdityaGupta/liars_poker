"""Short integration gates on the actual 69-claim, 246-hand game."""
import os,sys,json,time,gc,argparse
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55,Opponent55
from scripts.pbs_fixed_seat import SeatValue
from scripts.pbs_seat_search import SeatEngine,AvgEngine,SeatSearch
from scripts.pbs_adaptive_seat import AdaptiveSearch
from scripts.pbs_seat_collection import collect
from scripts.pbs55_query_learning import QueryCapture
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.run_pbs30 import atomic_json

def main(a):
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high');torch.manual_seed(37)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rows=[]
    def log(**kw):print(json.dumps(kw),flush=True)
    d,t,c=game55('cuda');net=SeatValue(d,t,c).cuda().eval()
    # Nonzero residual is essential: a zero-output smoke would hide cache errors.
    with torch.no_grad():net.trunk[-1].weight.normal_(std=.002)
    with torch.no_grad():
        for cls in (SeatEngine,AvgEngine):
            for actor in (0,1):
                tree=SharedMassTree(d,t,40,actor,depth=2);x=torch.rand(2,len(d),device=d.device);x/=x.sum(1,keepdim=True);y=x.flip(1)
                x[0,::2]=0;x/=x.sum(1,keepdim=True)
                graph=cls(tree,net,2,graph=True);eager=cls(tree,net,2,graph=False)
                aa=graph.run(x,y,64,trace=True);bb=eager.run(x,y,64,trace=True)
                torch.testing.assert_close(aa['trace'],bb['trace'],atol=2e-4,rtol=2e-3)
                for s in (0,1):torch.testing.assert_close(aa['values'][s],bb['values'][s],atol=1e-5,rtol=1e-4)
                if cls is AvgEngine:torch.testing.assert_close(aa['belief_trace'],bb['belief_trace'],atol=1e-5,rtol=1e-4)
                rows.append(dict(check='graph_vs_eager',engine=cls.__name__,actor=actor,passed=True))
                del aa,bb,graph,eager;gc.collect();torch.cuda.empty_cache()
        for arm in ('A','B'):
            capture=QueryCapture(d.device,130)
            kw=dict(batches=(8,16,32),adaptive=True,capture=capture,refresh=4)
            search=AdaptiveSearch(d,t,net,root_updates=64,deep_updates=32,**kw) if arm=='A' else SeatSearch(d,t,net,method='average',**kw)
            begin=time.perf_counter();data,stats=collect(search,64,32,log,opening_updates=64)
            assert all(bool(torch.isfinite(data[k]).all()) for k in ('v0','v1','x','y'))
            assert max(float(data[k].abs().max()) for k in ('v0','v1'))<1.001
            assert capture.finish() is not None
            rows.append(dict(check='collection',arm=arm,seconds=time.perf_counter()-begin,stats=stats))
            search.clear();capture.enabled=False
            if a.opponent:
                op=Opponent55(path=a.opponent);result=evaluate_claim_order(search,op,8,log,updates=64,seed=3841,controls=False)
                assert result['complete'];rows.append(dict(check='evaluation',arm=arm,result=result));del op
            search.clear();del search;gc.collect();torch.cuda.empty_cache()
    atomic_json(out/'validation.json',dict(passed=True,checks=rows))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--opponent');main(p.parse_args())
