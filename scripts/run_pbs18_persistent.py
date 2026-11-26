"""Finite, exactly scored comparison of persistent growing-tree CFR+ recipes."""
import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import time
import traceback
import torch

from scripts.pbs18_core import game18
from scripts.pbs18_persistent import ExactCompletion, engine, grow, save_checkpoint, load_checkpoint, uniform_suffix_model
from scripts.pbs_gsg_search import GSGTree, edge_count, select_growth


def utc(): return datetime.now(timezone.utc).isoformat()


def atomic(path, data):
    path = Path(path); temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2)); temp.replace(path)


def sync(d):
    if d.is_cuda: torch.cuda.synchronize()


@torch.no_grad()
def main(a):
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    if (out/'results.json').exists(): raise RuntimeError('Use a fresh output directory; completed results are retained')
    torch.set_num_threads(a.threads)
    d, truth, counts = game18(a.device)
    if a.double: d, truth = d.double(), truth.double()
    net, _ = uniform_suffix_model(d, truth, a.matrix_mix)
    start = time.perf_counter(); rows = []
    schedule = json.loads(Path(a.schedule).read_text()) if a.schedule else []
    if a.schedule: assert len(schedule)==a.stages
    def event(stage, **kw):
        row = dict(utc=utc(), elapsed_seconds=time.perf_counter()-start, stage=stage, **kw)
        atomic(out/'status.json', row)
        with (out/'events.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
        print(json.dumps(row), flush=True)
    event('exact_evaluator_setup')
    exact = ExactCompletion(d, truth)
    target = a.edges or edge_count(18, 4, opening=True)
    manifest = dict(vars(a), target_edges=target, initial_edges=edge_count(18, 2, opening=True),
        uniform4_edges=edge_count(18, 4, opening=True), claims=18, hands=10,
        full_tree_edges=exact.tree.e, completion='uniform legal actions after first frontier CONTINUE',
        evaluation='exact unrestricted whole-game best responses', averaging='linear, pre-update, own realization reach',
        value_model='exact fixed uniform suffix' if a.matrix_mix == 1 else 'interpolated CALL/uniform matrix', utc=utc())
    atomic(out/'manifest.json', manifest)
    event('exact_evaluator_ready', seconds=time.perf_counter()-start, full_edges=exact.tree.e)

    def score(e, arm, phase, updates, work, solve_seconds, setup_seconds):
        event('evaluating', arm=arm, phase=phase, updates=updates, edges=e.tree.e)
        sync(d); before=time.perf_counter(); result=exact.score(e); sync(d)
        elapsed=time.perf_counter()-before
        _, _, values, br = e.inspect()
        mass=(e.base[0]*(e.base[1]@d.T)).sum()
        surrogate_gap=50*sum((br[s][:,0]*e.base[s]).sum()/mass for s in (0,1))
        p=e.average(); cols=e.tree.column[e.tree.seat_edges[0]]
        root=e.tree.parents[0] == 0
        opening=(p[0][0,root]*(d.sum(1))[None]).sum(1)
        high=float(opening[cols[root] <= 4].sum())*100
        row=dict(arm=arm,phase=phase,updates=updates,average_iterations=int(e.counter),
            edges=e.tree.e,extensions=len(e.tree.extensions), edge_updates=work,
            train_seconds=solve_seconds,setup_seconds=setup_seconds,evaluation_seconds=elapsed,
            high_card_percent=high,surrogate_gap_percent=float(surrogate_gap),
            frontier_depths=sorted({e.tree.masks[n].bit_count() for n in e.tree.boundary.cpu().tolist()}), **result)
        rows.append(row); atomic(out/'results.json', dict(manifest=manifest,rows=rows,schedule=schedule))
        event('scored', **row)
        save_checkpoint(out/f'{arm}.pt', e, e.tree.extensions)
        return row

    # The persistent arm selects one deterministic reach-based topology.
    # Every comparison replays that identical topology, avoiding selection noise.
    for arm in ('persistent','reset_average','legacy_reset'):
        event('arm_setup', arm=arm)
        before=time.perf_counter(); e=engine(d,truth,net,graph=a.graph); sync(d)
        setup_seconds=time.perf_counter()-before; train_seconds=0.; work=0; updates=0; ext=[]
        score(e,arm,'initial',updates,work,train_seconds,setup_seconds)
        for stage in range(a.stages):
            event('solving',arm=arm,growth_stage=stage,updates=updates,edges=e.tree.e)
            before=time.perf_counter(); e.advance(a.selection_updates); sync(d)
            train_seconds+=time.perf_counter()-before
            work+=e.tree.e*a.selection_updates; updates+=a.selection_updates
            score(e,arm,f'before_growth{stage+1}',updates,work,train_seconds,setup_seconds)
            if arm == 'persistent' and not a.schedule:
                p=e.average(); r=e.reaches(p,*e.base)
                mass=((r[0][:,e.tree.boundary]@d)*r[1][:,e.tree.boundary]).sum(-1)
                allowance=manifest['initial_edges']+(target-manifest['initial_edges'])*(stage+1)//a.stages-e.tree.e
                chosen,cost,details=select_growth(e.tree,mass,torch.zeros_like(mass),allowance,a.max_depth,share=0.)
                schedule.append(dict(stage=stage,chosen=chosen,cost=cost,details=details))
                atomic(out/'schedule.json',schedule)
            chosen=schedule[stage]['chosen']; ext+=chosen
            before=time.perf_counter()
            if chosen:
                e=grow(e,GSGTree(18,-1,0,d.device,2,ext),arm,graph=a.graph)
            sync(d);setup_seconds+=time.perf_counter()-before
            event('grown',arm=arm,growth_stage=stage+1,edges=e.tree.e,updates=updates)
        previous=0
        for additional in a.checkpoints:
            n=additional-previous; before=time.perf_counter(); e.advance(n); sync(d)
            train_seconds+=time.perf_counter()-before; work+=e.tree.e*n; updates+=n; previous=additional
            score(e,arm,f'final{additional}',updates,work,train_seconds,setup_seconds)
        if arm=='persistent': persistent_work=work
        # Verify the saved checkpoint has all state needed for another iteration.
        loaded,loaded_ext=load_checkpoint(out/f'{arm}.pt',a.device,graph=False)
        for key in ('reg','sums','frontier_sum'):
            for x,y in zip(getattr(e,key),getattr(loaded,key)): torch.testing.assert_close(x,y,rtol=0,atol=0)
        assert list(e.tree.extensions)==loaded_ext
        loaded.close(); e.close(); del loaded,e; gc.collect()

    # Full-final-tree baseline plus a matching public-edge-update budget.
    before=time.perf_counter(); e=engine(d,truth,net,ext,graph=a.graph); sync(d)
    setup_seconds=time.perf_counter()-before; train_seconds=0.; updates=0; work=0
    matched=max(1,round(persistent_work/e.tree.e))
    points=sorted(set([a.selection_updates]+a.checkpoints+[matched]))
    for count in points:
        event('solving',arm='fixed_final_tree',updates=updates,target=count,edges=e.tree.e)
        n=count-updates; before=time.perf_counter(); e.advance(n); sync(d)
        train_seconds+=time.perf_counter()-before; work+=e.tree.e*n; updates=count
        score(e,'fixed_final_tree','matched_work' if count==matched else f'fixed{count}',updates,work,train_seconds,setup_seconds)
    e.close()
    before=time.perf_counter(); e=engine(d,truth,net,depth=4,graph=a.graph); sync(d)
    setup_seconds=time.perf_counter()-before; train_seconds=0.; updates=0;work=0
    for count in sorted(set(a.checkpoints+[matched])):
        n=count-updates;before=time.perf_counter();e.advance(n);sync(d)
        train_seconds+=time.perf_counter()-before;work+=e.tree.e*n;updates=count
        score(e,'uniform4',f'fixed{count}',updates,work,train_seconds,setup_seconds)
    e.close()
    event('complete', results=str(out/'results.json'), rows=len(rows), matched_fixed_updates=matched)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--device',default='cuda')
    p.add_argument('--edges',type=int,default=0);p.add_argument('--stages',type=int,default=8)
    p.add_argument('--selection-updates',type=int,default=16);p.add_argument('--max-depth',type=int,default=12)
    p.add_argument('--checkpoints',type=int,nargs='+',default=[64,256,1024]);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--matrix-mix',type=float,default=1.);p.add_argument('--double',action='store_true')
    p.add_argument('--schedule',help='Replay a saved topology schedule, including for the persistent arm')
    p.add_argument('--graph',action=argparse.BooleanOptionalAction,default=True)
    args=p.parse_args()
    try: main(args)
    except Exception:
        out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
        atomic(out/'status.json',dict(stage='failed',error=traceback.format_exc(),utc=utc()))
        raise
