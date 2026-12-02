"""Numerical comparison of the selected H100 contraction in actual CFR passes."""
import argparse
import json
import torch
from scripts.pbs_six_common import OUT,atomic,event
from scripts.pbs_six_frozen_game import frozen_game
from scripts.pbs_continuation_game_engine import ContinuationGameBank
from scripts.pbs_stream_engine import Arena,StreamEngine,uniform_counts


@torch.no_grad()
def main(a):
    torch.set_num_threads(4);torch.manual_seed(161607)
    d,t,c,net,_,_=frozen_game(OUT/'benchmark_full10m_topology',69)
    config=json.loads(a.config)
    t=t[:,:,:18];net=ContinuationGameBank(d,t,net.experts[:18])
    records=[]
    for last in (1,6,12):
        n,l,edges=uniform_counts(17-last)
        plan=dict(second=last,batch=2,nodes=n,leaves=l,edges=edges)
        engines=[]
        for index,cfg in enumerate((None,config)):
            arena=Arena([plan],len(d),leaf_rows=1024)
            e=StreamEngine(arena,d,t,net,last,2,game_matmul_config=cfg);e.fast_cf=True
            if index==1 and getattr(a,'fast_calls',False):
                from scripts.pbs_fast_call_backup import enable
                enable(e)
            e.compile_halves();engines.append(e)
        roots=[torch.rand(2,len(d),device='cuda') for _ in (0,1)]
        for r in roots:r[:,::5]=0;r/=r.sum(-1,keepdim=True)
        prefix=[torch.ones_like(r) for r in roots]
        max_value=max_reg=0.
        for step in range(128):
            for seat in (0,1):
                outputs=[]
                for e in engines:
                    for s in (0,1):e.normalize(e.reg[s],s,out=e.p[s])
                    outputs.append(e.run_half(seat,roots,prefix,step).clone())
                error=float((outputs[0]-outputs[1]).abs().max());max_value=max(max_value,error)
                torch.testing.assert_close(outputs[0],outputs[1],atol=2e-9,rtol=2e-4)
            if step in (0,31,127):
                for aa,bb in zip([*engines[0].reg,engines[0].choice_reg,engines[0].response_reg],
                                 [*engines[1].reg,engines[1].choice_reg,engines[1].response_reg]):
                    if aa.numel():max_reg=max(max_reg,float((aa-bb).abs().max()))
                event(stage='h100_compute_gate_progress',last=last,updates=step+1,max_value_error=max_value,max_regret_error=max_reg)
        records.append(dict(last=last,updates=128,max_value_error=max_value,max_regret_error=max_reg))
        for e in engines:e.graphs.clear()
        del engines,e,arena;torch.cuda.empty_cache()
    result=dict(passed=True,config=config,fast_calls=getattr(a,'fast_calls',False),rows=records)
    name='h100_fast_calls_gate' if getattr(a,'fast_calls',False) else 'h100_compute_gate'
    atomic(OUT/f'{name}.json',result);event(stage=name,**result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True)
    p.add_argument('--fast-calls',action='store_true');main(p.parse_args())
