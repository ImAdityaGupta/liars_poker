"""Bounded cold representation test with exact conditional opponent messages."""
import argparse,gc,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_sog_learning_lab import model,FloorFitData,fit,save_model,ActorFloorLeaf
from scripts.pbs_sog import BatchedSOGLeaf
from scripts.run_pbs_sog import atomic
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')


def log(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    atomic(OUT/'hand_messages_status.json',v)
    with (OUT/'hand_messages_events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)


@torch.no_grad()
def inference_gate(net,data):
    for actor in (0,1):
        ids=torch.where(data.actor==actor)[0][:32]
        x,y,last=data.x[ids],data.y[ids],data.last[ids]
        service=BatchedSOGLeaf(ActorFloorLeaf(net),last,actor,256)
        expected=data.predict(net,ids).chunk(2,1)
        for seat,mass in [(0,y@net.deal.T),(1,x@net.deal)]:
            service.slot=seat;got=service.value(x,y,seat)
            torch.testing.assert_close(got,expected[seat]*mass,rtol=5e-4,atol=5e-10)
        del service
    for n in (32,256,1024):
        ix=torch.arange(n,device=data.x.device)%len(data.rows)
        for _ in range(2):net.trunk(data.f[ix])
        torch.cuda.synchronize();tic=time.perf_counter()
        for _ in range(8):net.trunk(data.f[ix])
        torch.cuda.synchronize();log(stage='inference',batch=n,seconds=(time.perf_counter()-tic)/8)


def main(a):
    d,t,c=setup();rows=[]
    for name in ('labels.pt','expanded_labels.pt','query_coverage_labels.pt'):
        rows.extend(torch.load(OUT/name,map_location='cpu',weights_only=False))
    net=model(d,t,c,'messages',211101);data=FloorFitData(net,rows)
    original=data.valid[data.valid<1024];queries=data.valid[data.valid>=6268]
    inference_gate(net,data)
    log(stage='start',parameters=sum(p.numel() for p in net.parameters()),rows=len(rows),steps=a.steps)
    def event(**v):log(original_valid=data.metrics(net,original),query_valid=data.metrics(net,queries),**v)
    fit(net,data,a.steps,batch=256,log=event,checkpoints=(0,250,1000,2000,4000))
    inference_gate(net,data)
    save_model(OUT/'messages_floorfit_211101.pt',net,'messages',rows=len(rows),call_floor=True,
               valid=data.metrics(net,original),query_valid=data.metrics(net,queries))
    log(stage='complete')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=4000)
    try:main(p.parse_args())
    except Exception:log(stage='failed',error=traceback.format_exc());raise
