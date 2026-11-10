"""Measure complete production matches without changing the trained policy."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, json, sys, time, fcntl
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs69_runtime import game69, new_model, EvaluationSearch, Opponent69
from scripts.pbs30_range_eval import evaluate_ranges
from scripts.run_pbs30 import atomic_json


class TimedSearch(EvaluationSearch):
    def __init__(self,*args,report,**kwargs):
        super().__init__(*args,**kwargs)
        self.report=report;self.depth=0;self.measurements=[]

    def solve(self,last,actor,x,y,updates,*args,**kwargs):
        outer=self.depth==0;self.depth+=1
        if outer:torch.cuda.synchronize();start=time.perf_counter()
        try:return super().solve(last,actor,x,y,updates,*args,**kwargs)
        finally:
            self.depth-=1
            if outer:
                torch.cuda.synchronize()
                row=dict(last=int(last),actor=int(actor),rows=len(x),updates=updates,
                         seconds=time.perf_counter()-start)
                self.measurements.append(row);self.report(kind='search',**row)


def main(a):
    base=Path('artifacts/pbs69_20261105');out=base/'match_benchmark';out.mkdir(exist_ok=True)
    def report(**event):
        event['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
        print(json.dumps(event),flush=True)
        atomic_json(out/'status.json',event)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
    report(kind='waiting_for_training_pause')
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert (base/'main/PAUSE').exists()
        torch.set_num_threads(1);torch.manual_seed(20261105)
        torch.use_deterministic_algorithms(True);torch.set_float32_matmul_precision('high')
        tuning=json.loads((base/'tuning.json').read_text())['selected']
        snapshot=sorted((base/'main').glob('round*.pt'))[-1]
        state=torch.load(snapshot,map_location='cpu',weights_only=False)
        d,t,c=game69('cuda');net=new_model(d,t,c);net.load_state_dict(state['model']);net.eval()
        net.chunk=tuning['inference_chunk']
        search=TimedSearch(d,t,net,canonical_batch=tuning['batch'],report=report)
        started=time.perf_counter();opponent=Opponent69(a.opponent)
        load_seconds=time.perf_counter()-started
        report(kind='production_match_start',snapshot=str(snapshot),updates=512,
               games_per_seat=a.games,match_batch=a.batch,search_batch=tuning['batch'],
               opponent=a.opponent,opponent_load_seconds=load_seconds)
        torch.cuda.reset_peak_memory_stats()
        result=evaluate_ranges(search,512,1,a.games,a.seconds,report,
            seed=2026110501,batch=a.batch,opponent=a.opponent,fixed_opponent=opponent)
        record=dict(snapshot=str(snapshot),opponent_load_seconds=load_seconds,
                    result=result,search_calls=search.measurements,
                    search_seconds=sum(r['seconds'] for r in search.measurements),
                    peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                    peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        atomic_json(out/f'{a.opponent}_{a.games}_{a.batch}.json',record)
        report(kind='benchmark_complete',result=result,search_seconds=record['search_seconds'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--opponent',default='B')
    p.add_argument('--games',type=int,default=256);p.add_argument('--batch',type=int,default=256)
    p.add_argument('--seconds',type=int,default=1800)
    main(p.parse_args())
