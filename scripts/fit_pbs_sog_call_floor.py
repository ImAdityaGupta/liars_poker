"""Cold fit with the legal-CALL constraint present during both training and play."""
import gc,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_sog_learning_lab import model,FloorFitData,fit,save_model
from scripts.run_pbs_sog import atomic
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')

def log(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());atomic(OUT/'floor_fit_status.json',v)
    with (OUT/'floor_fit_events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)

def main():
    d,t,c=setup();rows=[]
    for name in ('labels.pt','expanded_labels.pt','query_coverage_labels.pt'):
        rows.extend(torch.load(OUT/name,map_location='cpu',weights_only=False))
    net=model(d,t,c,'small',211101);data=FloorFitData(net,rows);original=data.valid[data.valid<1024]
    before=torch.load(OUT/'small_coverage_211101.pt',map_location='cpu',weights_only=False)
    prior=model(d,t,c,before['arch'],state=before['model'])
    log(stage='posthoc_reference',original_valid=data.metrics(prior,original),valid=data.metrics(prior))
    del prior;gc.collect();torch.cuda.empty_cache()
    fit(net,data,8000,log=lambda **v:log(original_valid=data.metrics(net,original),**v))
    save_model(OUT/'small_floorfit_211101.pt',net,'small',rows=len(rows),call_floor=True,valid=data.metrics(net,original))
    log(stage='complete')

if __name__=='__main__':main()
