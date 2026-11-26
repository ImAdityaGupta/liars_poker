"""Matched cold smooth-output screen; same saved targets and initial weights."""
import argparse,gc,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_sog_learning_lab import model,FitData,fit,save_model
from scripts.run_pbs_sog import atomic
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')
def log(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());atomic(OUT/'output_screen_status.json',v)
    with (OUT/'output_screen_events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)
def main(a):
    if a.launch:
        import subprocess
        with (OUT/'output_screen.log').open('a') as f:p=subprocess.Popen([sys.executable,'-u',__file__],stdout=f,stderr=f,stdin=subprocess.DEVNULL,start_new_session=True)
        print(p.pid);return
    d,t,c=setup();rows=torch.load(OUT/'labels.pt',map_location='cpu',weights_only=False)
    net=model(d,t,c,'small');cache=FitData(net,rows)
    for arch in ('small_rational','large_rational','shared'):
        for seed in (211101,211102):
            tag=f'{arch}_{seed}';path=OUT/f'{tag}.pt'
            if path.exists():continue
            net=model(d,t,c,arch,seed)
            with torch.no_grad():
                assert net.input_size==cache.f.shape[1]
                pp=cache.predict(net,cache.valid)
                torch.testing.assert_close(pp,cache.baseline[cache.valid],rtol=1e-4,atol=3e-6)
            fit(net,cache,8000,log=lambda **v:log(arch=arch,seed=seed,**v))
            save_model(path,net,arch,seed=seed,steps=8000,valid=cache.metrics(net))
            del net;gc.collect();torch.cuda.empty_cache()
    log(stage='complete')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true')
    try:main(p.parse_args())
    except Exception:log(stage='failed',error=traceback.format_exc());raise
