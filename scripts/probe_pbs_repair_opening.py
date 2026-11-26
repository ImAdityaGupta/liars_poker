"""Bounded production-size opening memory/timing gate, no scoring claim."""
import argparse,gc,json,os,sys,time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_matrix_extension import prepare_legacy,make_agent
from scripts.pbs_repair_search import RepairSearch
from scripts.run_pbs_repair_diagnostic import OUT,event
from scripts.run_pbs30 import atomic_json


def main(a):
    d,t,c=setup();prepare_legacy()
    agent=make_agent('A011',d,t,c,{'H152':'artifacts/reference_hybrid152k/average_policy'})
    net=agent.search.net;net.eval();net.requires_grad_(False)
    topology=json.loads(Path('artifacts/pbs_gsg_20261118/opening_topology.json').read_text())['extensions']
    if a.base_only:topology=[]
    search=RepairSearch(d,t,net=net,average_leaves=True,updates=2048,support='protect_opponent',leaf_chunk=a.chunk)
    x=d.new_ones(1,len(d))/len(d);start=time.perf_counter()
    e,cx,cy,m,z=search.prepare(-1,0,x,x,extensions=topology)
    event(kind='opening_probe_setup',edges=e.tree.e,chunk=a.chunk,seconds=time.perf_counter()-start)
    measured=[]
    for grouped in ([False,True] if a.compare_groups else [True]):
        e.leaf.grouped=grouped
        tick=time.perf_counter();e.stream(cx,cy,a.updates,{},lambda *v:None,log=event);torch.cuda.synchronize()
        first_seconds=time.perf_counter()-tick
        tick=time.perf_counter();e.stream(cx,cy,a.updates,{},lambda *v:None,log=event);torch.cuda.synchronize()
        measured.append(dict(grouped=grouped,first_seconds=first_seconds,seconds=time.perf_counter()-tick))
    if a.frontier:
        tick=time.perf_counter();reach,deviation=e.frontier_scores(True);torch.cuda.synchronize()
        assert bool(torch.isfinite(reach).all()&torch.isfinite(deviation).all())
        event(kind='opening_frontier_probe',seconds=time.perf_counter()-tick,
              reach_mass=float(reach.sum()),deviation_mass=float(deviation.sum()))
    result=dict(passed=True,edges=e.tree.e,updates=a.updates,chunk=a.chunk,
                seconds=measured[-1]['seconds'],measurements=measured,peak_gib=torch.cuda.max_memory_allocated()/2**30,
                cpu_residual_cache=True,base_only=a.base_only)
    atomic_json(OUT/f'opening_probe_{a.chunk}_{int(a.base_only)}.json',result);event(kind='opening_probe_complete',**result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--updates',type=int,default=8);p.add_argument('--chunk',type=int,default=8192)
    p.add_argument('--base-only',action='store_true');p.add_argument('--compare-groups',action='store_true')
    p.add_argument('--frontier',action='store_true')
    p.add_argument('--grouped-only',dest='compare_groups',action='store_false');p.set_defaults(compare_groups=True)
    main(p.parse_args())
