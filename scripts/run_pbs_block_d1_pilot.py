"""Finite controlled D1 pilot. Large opening arrays stay on VM RAM only."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,fcntl,gc,hashlib,json,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.benchmark_pbs_block_d1 import setup,search
from scripts.pbs_block_response_service import OpeningBank,BlockPopulation,BlockD1,BlockQueryStore
from scripts.pbs_block_d1_eval import trajectory,assessment
from scripts.pbs55_runtime import Opponent55
from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
from scripts.run_pbs30 import atomic_json

OUT=Path('artifacts/pbs_block_d1_pilot_20261116')
REPORT=Path('docs/experiments/showdown_rank6/2026-11-16_04-08-00_5v5_block_aware_d1.md')

def log(**kw):
    kw['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());atomic_json(OUT/'status.json',kw)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(kw)+'\n')
    print(json.dumps(kw),flush=True)

@torch.no_grad()
def main(a):
    OUT.mkdir(exist_ok=True,parents=True)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    started=time.perf_counter();d,t,c=setup();s=search(d,t,c,2)
    seed=16164501;P=a.particles;N=a.games;T=512
    probe=BlockPopulation(s,0,T,P,seed=seed)
    construction=probe.draw_bank(0)
    rng=np.random.default_rng(seed+5000003);w=np.arange(1,T+1,dtype=float);w/=w.sum()
    scoring=torch.tensor(rng.choice(np.arange(1,T+1),2*N,p=w))
    draws=torch.cat((construction,scoring));log(kind='shared_opening',updates=T,sampled_draws=len(draws))
    bank=OpeningBank.build(s,T,draws,log=log);opening_seconds=time.perf_counter()-started
    small=OpeningBank(bank.mean,bank.sampled[:P],bank.belief[:P],construction,T)
    atomic_json(OUT/'manifest.json',dict(seed=seed,updates=T,particles=P,games_per_seat=N,opening_seconds=opening_seconds,
        opening_ram_gib=bank.bytes/2**30,scoring='independent hidden draws; exact compatible-hand integration; unit hybrid action controls',
        source_sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
            [__file__,'scripts/pbs_block_response_service.py','scripts/pbs_block_d1_eval.py']}))
    log(kind='opening_ready',seconds=opening_seconds,ram_gib=bank.bytes/2**30)
    stores=[BlockQueryStore(OUT/f'queries_p{seat+1}.sqlite',dict(seed=seed,seat=seat,particles=P,updates=T,method='half_exact_v1')) for seat in (0,1)]
    attackers=[BlockD1(BlockPopulation(s,seat,T,P,seed=seed,batch=4,store=stores[seat],log=log,
                                     deadline=started+a.seconds,opening_bank=small)) for seat in (0,1)]
    op=Opponent55(path='artifacts/reference_hybrid152k/average_policy')
    controls=HybridRolloutControls(op,t,counts=(1024,4096),seed=seed+900000007,inference_rows=65536)
    records=[];limited=False
    for game in range(N):
        for seat in (0,1):
            ix=P+2*game+seat;log(kind='game_start',seat=seat,game=game+1,total=N)
            try:r=trajectory(s,attackers[seat],seat,bank.sampled[ix],bank.belief[ix],seed+1009*game+701*seat,controls,log)
            except TimeoutError:
                limited=True;log(kind='pilot_budget',completed=len(records),seconds=time.perf_counter()-started);break
            r.update(seat=seat,game=game+1);records.append(r)
            for store in stores:store.commit()
            atomic_json(OUT/'records.json',records);atomic_json(OUT/'partial.json',assessment(records,False))
            log(kind='game_complete',**r)
        if limited:break
    result=assessment(records,len(records)==2*N);result.update(seconds=time.perf_counter()-started,opening_seconds=opening_seconds,
        controls=controls.stats(),records=len(records),requested=2*N,budget_limited=limited)
    atomic_json(OUT/'results.json',result)
    for store in stores:store.close()
    with REPORT.open('a',encoding='utf8') as f:
        f.write('\n\n### Controlled D1 pilot\n\n'+f'{len(records)}/{2*N} trajectories, {result["seconds"]/60:.1f}min; opening {opening_seconds/60:.1f}min. '+
                'Both raw and fixed-unit controlled scores saved. Incomplete time-limited samples have no reported CIs. '+
                'The attacker uses finite past-state sampling and exact fresh-iterate moments; this is not exact exploitability.\n\n'+
                '```json\n'+json.dumps(result,indent=2)+'\n```\n')
    log(kind='complete',result=result)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--games',type=int,default=8);p.add_argument('--particles',type=int,default=4)
    p.add_argument('--seconds',type=float,default=2700);a=p.parse_args()
    try:main(a)
    except Exception:
        OUT.mkdir(exist_ok=True,parents=True);log(kind='failed',error=traceback.format_exc());raise
