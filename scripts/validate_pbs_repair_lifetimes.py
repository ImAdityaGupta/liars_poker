"""Full-size campaign memory regression: frozen opening, queries, export/resume.

Writes only lifetime_fix evidence, never production prefixes/scores. No reduced
hand support, neural batch size, tree depth, or value precision. The same
paused legacy process remains on the device during this test.
"""
import argparse,gc,hashlib,importlib.util,json,os,sys,time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_matrix_extension import prepare_legacy,make_agent
from scripts.pbs_repair_search import RepairSearch,RepairEngine
from scripts.run_pbs_repair_campaign import loadz,savez,model_attack,opening_callback,release_model_workspaces
from scripts.pbs_surrogate_attacker import load_opening_mean
from scripts.pbs55_runtime import Opponent55
from scripts.pbs_general_d1_eval import TensorRows,initial,play
from scripts.pbs_general_block_response import Topology,gsg_mean_rows
from scripts.pbs_gsg_eval import linear_draw
from scripts.pbs_gsg_search import GSGTree
from scripts.run_pbs30 import atomic_json

OUT=Path('artifacts/pbs_repair_20261120/lifetime_fix')
FOLDER=OUT.parent/'learned_gsg_o4096_m2048_v2'


def note(**values):
    values['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    print(json.dumps(values),flush=True)
    with (OUT/'validation_events.jsonl').open('a') as f:f.write(json.dumps(values)+'\n')


def memory():
    torch.cuda.synchronize()
    return dict(allocated_gib=torch.cuda.memory_allocated()/2**30,
                reserved_gib=torch.cuda.memory_reserved()/2**30,
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                free_gib=torch.cuda.mem_get_info()[0]/2**30)


@torch.no_grad()
def parity():
    from scripts.pbs18_core import game18
    from scripts.pbs_fixed_seat import SeatValue
    spec=importlib.util.spec_from_file_location('repair_before_lifetimes',OUT/'before/pbs_repair_search.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    torch.manual_seed(8723);torch.use_deterministic_algorithms(True)
    checked=[]
    for dtype in (torch.float32,torch.float64):
        d,t,c=(z.to(dtype) for z in game18('cuda'))
        net=SeatValue(d,t,c,width=16).cuda().to(dtype).eval()
        net.trunk[-1].weight.normal_(0,.015)
        x=torch.rand(2,len(d),device='cuda',dtype=dtype);x/=x.sum(-1,keepdim=True)
        y=torch.rand_like(x);y/=y.sum(-1,keepdim=True)
        mapping=dict(p1=torch.arange(len(d),device='cuda'),p2=torch.arange(len(d),device='cuda'))
        for actor in (0,1):
            tree=GSGTree(t.shape[-1],8,actor,'cuda',4)
            states=[]
            for cls in (old.RepairEngine,RepairEngine):
                e=cls(tree,d,t,2,net=net,mapping=mapping,full_truth=t,
                      average_leaves=True,graph=False,cpu_cache=True,leaf_chunk=4096)
                trace=[]
                e.stream(x,y,16,{3:None,8:None,16:None},lambda it,z,p,b:trace.append(
                    tuple(v.cpu().clone() for v in (*p,*b))))
                states.append((trace,e.checkpoint_state()));e.close();del e
            for trace0,trace1 in zip(states[0][0],states[1][0]):
                for a,b in zip(trace0,trace1):torch.testing.assert_close(a,b,atol=0,rtol=0)
            for key in states[0][1]:
                a,b=states[0][1][key],states[1][1][key]
                for v,w in zip(a if isinstance(a,list) else [a],b if isinstance(b,list) else [b]):
                    torch.testing.assert_close(v,w,atol=0,rtol=0)
            checked.append(dict(dtype=str(dtype),actor=actor,batch=2,updates=16))
    gc.collect();torch.cuda.empty_cache()
    note(kind='bit_exact_old_engine_parity',cases=checked)
    return checked


@torch.no_grad()
def main(args):
    OUT.mkdir(parents=True,exist_ok=True)
    equal=parity()
    d,t,c=setup();prepare_legacy()
    agent=make_agent('A011',d,t,c,{'H152':'artifacts/reference_hybrid152k/average_policy'})
    net=agent.search.net.eval();net.requires_grad_(False)
    hybrid=Opponent55('artifacts/reference_hybrid152k/average_policy')
    old_topo,old_mean,_=load_opening_mean(Path('artifacts/pbs_own_d1_20261119/preserved_openings/GSG'))
    known=[model_attack(d,t,c,hybrid,old_topo,old_mean,s) for s in (0,1)]
    data=loadz(FOLDER/'opening_mean.pt.zst')
    attacks=[model_attack(d,t,c,hybrid,data['topology'],data['mean'],s) for s in (0,1)]
    search=RepairSearch(d,t,net=net,average_leaves=True,updates=2048,opening_updates=4096,
                       late_updates=512,refresh=4,support='original',leaf_chunk=16384,log=note)
    search.before_prepare=lambda:release_model_workspaces(known+attacks)
    topology=json.loads((FOLDER/'opening_topology.json').read_text())
    note(kind='models_loaded',**memory())
    x=d.new_ones(1,len(d))/len(d)
    e,cx,cy,mapping,metrics=search.prepare(-1,0,x,x,extensions=topology['extensions'])
    topo=Topology(e.tree)
    rows=TensorRows(e.tree,e.p,e.sums,mapping,d,t,x,x,raw_beliefs=True,topology=topo)
    queries=[]
    def consume(it,_,p,b):
        for seat in (0,1):
            seed=202611200400+100003*seat+10000019*2
            state=initial(d,seat,seed)
            rng=np.random.default_rng();rng.bit_generator.state=state['rng']
            linear_draw(rng,4096);state['rng']=rng.bit_generator.state
            state=play(search,attacks[seat],state,rows,0,stop_ply=3)
            path=OUT/f'probe_prefix_p{seat+1}.pt.zst';savez(path,state)
            recovered=loadz(path)
            assert recovered['actions']==state['actions'] and recovered['rng']==state['rng']
            torch.testing.assert_close(recovered['joint'],state['joint'],atol=0,rtol=0)
            queries.append(dict(seat=seat,actions=state['actions'],done=state['done']))
        # Exercise a nonterminal fresh attack query as well, even if both random
        # trajectories end early. Only public history goes to the attacker.
        attacks[0].choices([(1<<0)|(1<<1)|(1<<2)])
        note(kind='opening_callback_with_fresh_queries',**memory())
    before=memory();torch.cuda.reset_peak_memory_stats();tick=time.perf_counter()
    if args.trace_memory:
        last={}
        def trace(frame,event,arg):
            if frame.f_code.co_name!='step' or not frame.f_code.co_filename.endswith('pbs_repair_search.py'):
                return trace
            if event in ('line','return'):
                if last:note(kind='step_line_memory',line=last['line'],**memory())
                last['line']=frame.f_lineno;torch.cuda.reset_peak_memory_stats()
            if event=='return':sys.settrace(None)
            return trace
        sys.settrace(trace)
    e.stream(cx,cy,args.updates,{2:None},opening_callback(consume,known+attacks),
             raw_beliefs=True,log=note)
    initial_pass=memory();seconds=time.perf_counter()-tick
    # Check resumability at the actual full tree without writing another 7 GiB
    # scratch artifact. Production already has a verified compressed checkpoint.
    checkpoint=e.checkpoint_state()
    e.stream(cx,cy,args.updates+4,{},lambda *v:None,resume=checkpoint,log=note)
    del checkpoint
    tick=time.perf_counter();frontier,_=e.frontier_scores(False)
    assert bool(torch.isfinite(frontier).all())
    del frontier
    moment=gsg_mean_rows(e,mapping,d,t,x,x,list(range(e.tree.e)),args.updates+4,topology=topo)
    assert moment.device.type=='cpu' and bool(torch.isfinite(moment).all())
    after_export=memory();del moment
    e.close();del rows,e,topo;gc.collect();torch.cuda.empty_cache()
    released=memory()
    result=dict(passed=True,bit_exact_parity=equal,edges=metrics['edges'],nodes=metrics['nodes'],
                hands=metrics['hands'],chunk=16384,updates=args.updates,
                callbacks=queries,seconds=seconds,initial_pass=initial_pass,after_export=after_export,
                after_release=released,initial=before,
                native_memory_owner_retained=82989,production_scores_modified=False)
    assert after_export['peak_allocated_gib']<22,'Less than 3 GiB working headroom'
    atomic_json(OUT/'validation.json',result);note(kind='validation_complete',**result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--updates',type=int,default=16)
    p.add_argument('--trace-memory',action='store_true')
    a=p.parse_args();assert a.updates%4==0;main(a)
