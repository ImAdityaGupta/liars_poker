"""Small real collection/query/fit/resume gate for the selected new model."""
import os,sys,argparse,json,gc
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_representation import make_model,compact_state
from scripts.pbs_representation_runtime import RepresentationSearch
from scripts.pbs_seat_collection import collect
from scripts.pbs55_query_learning import QueryCapture,label_queries,subset,FIELDS
from scripts.pbs55_weighted_learning import fit_weighted
from scripts.run_pbs30 import save,atomic_json


def main(a):
    torch.set_num_threads(1);torch.manual_seed(9943);torch.set_float32_matmul_precision('high');torch.use_deterministic_algorithms(True)
    d,t,c=game55('cuda');state=torch.load(a.model,map_location='cpu',weights_only=False)
    net=make_model(d,t,c,state['model_config'],state['model']).eval();opt=torch.optim.Adam(net.parameters(),lr=1e-4);opt.load_state_dict(state['optimizer'])
    capture=QueryCapture(d.device,94943);engine=RepresentationSearch(d,t,net,refresh=4,capture=capture,batches=(4,8,16),adaptive=True)
    def log(**kw):print(json.dumps(kw),flush=True)
    fresh,col=collect(engine,32,64,log,opening_updates=128);queries=capture.finish();capture.enabled=False;engine.clear()
    labels,qs=label_queries(engine,queries,log,60,updates=64,max_rows=128)
    assert all(bool(torch.isfinite(fresh[k]).all()) for k in ('x','y','v0','v1'))
    assert labels is not None
    engine.clear();del engine,capture;gc.collect();torch.cuda.empty_cache()
    rows=[{k:fresh[k] for k in FIELDS},labels[0]]
    fit=fit_weighted(net,opt,rows,steps=1200,batch=256,lr=1e-4,check_every=200,log=log)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    save(out/'checkpoint.pt',dict(model=compact_state(net),optimizer=opt.state_dict(),model_config=state['model_config']))
    restored=torch.load(out/'checkpoint.pt',map_location='cuda',weights_only=False)
    net2=make_model(d,t,c,restored['model_config'],restored['model']).eval()
    z={k:v[:16].cuda() for k,v in fresh.items() if k in FIELDS}
    with torch.no_grad():
        before=net.nonterminal(z['last'],z['x'],z['y'],z['actor']);after=net2.nonterminal(z['last'],z['x'],z['y'],z['actor'])
        assert all(torch.equal(x,y) for x,y in zip(before,after))
    result=dict(passed=True,model=a.model,collection=col,queries=qs,fit=fit,checkpoint_reload='bitwise predictions')
    atomic_json(out/'result.json',result);print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',required=True)
    p.add_argument('--out',default='artifacts/pbs55_representation_screen_20261110/learning_smoke');main(p.parse_args())
