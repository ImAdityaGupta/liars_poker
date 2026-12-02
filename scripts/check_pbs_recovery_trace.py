"""Matched replay on a real saved history; leave the production writer alone."""
import gc
import json
import time
import torch
from scripts.pbs_six_common import OUT,atomic
from scripts.pbs_partition_replay import PartitionReplay
from scripts.pbs_replay_graph import GraphPartitionReplay
from scripts.pbs_gpu_state import state_arrays
from scripts.pbs_six_frozen_game import frozen_game
from scripts.pbs_phase_timer import PhaseTimer

@torch.no_grad()
def main(partition=35,hands=64,full=False,mode=None,source='production_uniform6_10m_v1'):
    torch.set_num_threads(4)
    data=torch.load(OUT/f'recovery432_probe/partition_{partition}.pt',map_location='cpu',weights_only=False)
    counts=[sum(v['batch']==b for g in data['growth'] for v in g['expansions']) for b in range(data['plan']['batch'])]
    b=max(range(len(counts)),key=counts.__getitem__)
    print(json.dumps(dict(history_counts=counts,selected_row=b)),flush=True)
    plan={**data['plan'],'batch':1,'histories':data['plan']['histories'][b:b+1]}
    growth=[dict(iteration=g['iteration'],expansions=[{**v,'batch':0} for v in g['expansions'] if v['batch']==b]) for g in data['growth']]
    traces=[z[:,b:b+1,:hands] for z in data['traces']]
    if full:
        plan=data['plan'];growth=data['growth'];traces=[z[:,:,:hands] for z in data['traces']]
    d,truth,_,net,_,_=frozen_game(OUT/source,69)
    if hands<len(d):
        from scripts.pbs_continuation_game_engine import ContinuationGameBank
        d=d[:hands,:hands].contiguous();truth=truth[:hands,:hands].contiguous()
        net=ContinuationGameBank(d,truth,net.experts[:,:,:,:hands,:hands].contiguous())
    prior=d.new_full((1,len(d)),1/len(d))
    folder=OUT/f'recovery432_probe/real_history_p{partition}_h{hands}{"_full" if full else ""}{"_"+mode if mode else ""}';folder.mkdir(exist_ok=True)
    expected=None;rows=[]
    for name in ([mode] if mode else ('baseline','compact','graph')):
        started=time.perf_counter()
        klass=GraphPartitionReplay if name=='graph' else PartitionReplay
        from scripts.pbs_replay_workspace import ReplayWorkspace
        workspace=ReplayWorkspace(d,truth,net,[plan],growth=growth,averages=False,fast_cf=True)
        r=klass(d,truth,net,plan,data['index'],traces,[prior,prior],precision='fixed12',growth=growth,
                counters=data['counters'],average_start=data['average_start'],averages=False,
                collect_early=True,child_kernels=data['child_kernels'],compact_batches=name!='baseline',resident_reserve_bytes=512*2**20,
                workspace=workspace,progress=lambda **kw:print(json.dumps(dict(mode=name,**kw)),flush=True))
        if r.overlay is not None:
            r.overlay.fast_paths=True;r.overlay.fast_cf=True;r.overlay.bulk_support=True;r.overlay.fence_per_bundle=False
        timer=PhaseTimer();timer.enabled=name!='graph'
        timer.wrap(r.parent,'run_half','parent')
        if r.overlay is not None:timer.wrap(r.overlay,'prepare','children')
        timer.wrap(r.early,'record','early')
        r.advance(272);torch.cuda.synchronize();setup=time.perf_counter()-started
        phases_setup=timer.finish();timer.enabled=name!='graph'
        tick=time.perf_counter();r.advance();torch.cuda.synchronize();sec=time.perf_counter()-tick
        phases=timer.finish()
        state=[z.cpu().clone() for _,z in state_arrays(r.parent)]
        state.extend(z.cpu().clone() for z in r.early.rows[0])
        if r.overlay is not None:
            for g in r.overlay.groups[data['index']]:state.extend(z.cpu().clone() for _,z in state_arrays(r.overlay.load_child(g)))
        error=0.
        if expected is None:expected=state
        else:
            for u,v in zip(expected,state):
                if u.numel():error=max(error,float((u-v).abs().max()))
                torch.testing.assert_close(u,v,atol=2e-6,rtol=2e-5)
        row=dict(mode=name,setup_seconds=setup,last160_seconds=sec,max_error=error,
                 phases=phases,setup_phases=phases_setup,eligible=getattr(r,'eligible',None),graph_steps=getattr(r,'graph_steps',None),
                 max_gpu_gib=torch.cuda.max_memory_allocated()/2**30)
        print(json.dumps(row),flush=True);rows.append(row);atomic(folder/'result.json',dict(passed=False,rows=rows))
        del r,timer,workspace;gc.collect();torch.cuda.empty_cache()
    atomic(folder/'result.json',dict(passed=True,rows=rows))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--partition',type=int,default=35);p.add_argument('--hands',type=int,default=64)
    p.add_argument('--full',action='store_true');p.add_argument('--mode',choices=['baseline','compact','graph']);p.add_argument('--source',default='production_uniform6_10m_v1')
    a=p.parse_args();main(a.partition,a.hands,a.full,a.mode,a.source)
