"""Disposable saved-state CFR audit; no production regrets/RNG are modified."""
import argparse
import copy
import json
from pathlib import Path
import statistics
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from scripts.showdown_four_meta_core import Game,load,Columns,FourCFR,read_json,write_json


def audit(root,out):
    torch.set_num_threads(1);cfg=read_json(root/'config.json');out.mkdir(exist_ok=True)
    start=time.perf_counter();g=Game(load(root/'baseline'))
    paths=[root/'columns/selfplay',root/'columns/call_p2']+[root/f'columns/d1_p2_{i:02d}' for i in range(6)]
    print('Loading eight columns with four workers',flush=True)
    store=Columns(g,paths,gather_workers=16,loader_workers=4)
    load_seconds=time.perf_counter()-start
    s=FourCFR(g,store,1);s.restore(root/'solves/p2_06/checkpoint.pt.zst')
    def capture():
        return dict(iteration=s.iteration,regret=[x.cpu().clone() for x in s.regret],average=[x.cpu().clone() for x in s.average],menu=s.menu.cpu().clone(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
    base=capture()
    def restore():
        s.iteration=base['iteration']
        for kind in ('regret','average'):
            for dest,src in zip(getattr(s,kind),base[kind]):dest.copy_(src)
        s.menu.copy_(base['menu']);torch.set_rng_state(base['rng']);torch.cuda.set_rng_state(base['cuda_rng'])
    def step(parent):return s.update(cfg['deals'],cfg['microbatch'],parent)
    step(cfg['parent_batch']);restore()
    s.selected_leaf_lookup=False;step(cfg['parent_batch']);reference=capture();restore()
    s.selected_leaf_lookup=True;step(cfg['parent_batch']);candidate=capture()
    errors={}
    for kind in ('regret','average','menu','rng','cuda_rng'):
        aa=reference[kind] if isinstance(reference[kind],list) else [reference[kind]]
        bb=candidate[kind] if isinstance(candidate[kind],list) else [candidate[kind]]
        for i,(a,b) in enumerate(zip(aa,bb)):
            torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-5)
            errors[f'{kind}_{i}']=float((a.double()-b.double()).abs().max())
    del reference,candidate;restore()
    result=dict(source='p2_06',iteration=base['iteration'],load_seconds=load_seconds,correctness=errors,records=[])
    settings=[(False,cfg['parent_batch'],16),(True,cfg['parent_batch'],16),
              (True,131072,16),(True,1048576,16),(True,2097152,16),
              (True,1048576,8),(True,1048576,32)]
    for selected,parent,workers in settings:
        restore();s.selected_leaf_lookup=selected;store.configure_gather(workers)
        try:
            torch.cuda.reset_peak_memory_stats();step(parent)
            times=[step(parent)['seconds'] for _ in range(3)]
            row=dict(selected_leaf_lookup=selected,parent_batch=parent,gather_workers=workers,
                     median_seconds=statistics.median(times),seconds=times,peak_gib=torch.cuda.max_memory_allocated()/2**30)
        except torch.OutOfMemoryError:
            row=dict(selected_leaf_lookup=selected,parent_batch=parent,gather_workers=workers,error='CUDA OOM')
            torch.cuda.empty_cache()
        result['records'].append(row);write_json(out/'result.json',result);print(json.dumps(row),flush=True)
    valid=[r for r in result['records'] if 'median_seconds' in r]
    best=min(valid,key=lambda r:r['median_seconds'])
    result['best']=best
    restore();s.selected_leaf_lookup=best['selected_leaf_lookup'];store.configure_gather(best['gather_workers'])
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:step(best['parent_batch'])
    (out/'profile_cpu.txt').write_text(prof.key_averages().table(sort_by='self_cpu_time_total',row_limit=25))
    (out/'profile_gpu.txt').write_text(prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=25))
    # A measured, equivalent faster path can be used by subsequent production
    # solves. Keep deals, menu, update budget and all saved states unchanged.
    if best['median_seconds']<result['records'][0]['median_seconds']*.95:
        before=root/'config_before_cfr_speed_20261102.json'
        if not before.exists():write_json(before,cfg)
        cfg.update({k:best[k] for k in ('selected_leaf_lookup','parent_batch','gather_workers')})
        cfg['column_loader_workers']=4;write_json(root/'config.json',cfg)
        result['promoted']=True
    else:result['promoted']=False
    write_json(out/'result.json',result)
    print('CFR audit completed; production checkpoint untouched',flush=True)


if __name__=='__main__':
    import fcntl
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    out=a.root/'cfr_speed_20261102'
    with (a.root/'rotation_owner.lock').open('a') as outer,(a.root/'owner.lock').open('a') as inner,(a.root.parent/'showdown_rank6_rotation_20261028/owner.lock').open('a') as gpu:
        for lock in (outer,inner,gpu):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert read_json(a.root/'rotation.json')['stage']=='paused'
        audit(a.root,out)
