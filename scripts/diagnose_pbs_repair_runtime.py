"""Reproduce repaired-policy runtime failures without changing scores or RNGs.

Only carried public beliefs are read from saved states. Diagnostic draws are
explicit and produce no campaign score. Native faults are logged by faulthandler.
"""
import argparse
import faulthandler
import gc
import json
import os
import sys
import time
from pathlib import Path
import numpy as np

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
faulthandler.enable()

import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_matrix_extension import prepare_legacy, make_agent
from scripts.pbs_repair_search import RepairSearch
from scripts.run_pbs_repair_campaign import loadz, model_attack
from scripts.pbs_surrogate_attacker import load_opening_mean
from scripts.pbs55_runtime import Opponent55
from scripts.pbs_general_d1_eval import finish

OUT = Path('artifacts/pbs_repair_20261120/runtime_fix')
FOLDER = Path('artifacts/pbs_repair_20261120/learned_gsg_o4096_m2048_v2')


def note(**values):
    values['utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    print(json.dumps(values), flush=True)


def state_for(name):
    # The hybrid failure had not yet saved a continuation checkpoint. A finished
    # short-attacker state still carries the beliefs before its terminal CALL.
    choices = (FOLDER/'resume'/(name+'.pt.zst'), FOLDER/'prefixes'/(name+'.pt.zst'))
    path = next(p for p in choices if p.exists())
    state = loadz(path)
    return state, str(path)


@torch.no_grad()
def main(a):
    OUT.mkdir(parents=True, exist_ok=True)
    d, t, c = setup()
    prepare_legacy()
    agent = make_agent('A011', d, t, c, {'H152': 'artifacts/reference_hybrid152k/average_policy'})
    net = agent.search.net.eval()
    net.requires_grad_(False)
    search = RepairSearch(d, t, net=net, average_leaves=True, updates=2048,
                          opening_updates=4096, late_updates=512, refresh=4,
                          support='original', leaf_chunk=16384)
    note(kind='environment', torch=torch.__version__, cuda=torch.version.cuda,
         available_gib=torch.cuda.mem_get_info()[0]/2**30)
    if a.inventory:
        from scripts.pbs_repair_search import restrict_root
        from scripts.pbs_gsg_search import edge_count
        candidates=[]
        for path in sorted((FOLDER/'prefixes').glob('*.pt.zst')):
            state=loadz(path)
            if state['done']:continue
            root=state['history'];last=root.bit_length()-1
            x,y=(state[k].to(d.device) for k in ('x','y'))
            cd,ct,cx,cy,mapping=restrict_root(d,t,x,y,search.mass_budget)
            edges=edge_count(t.shape[-1]-last-1,4,False)
            candidates.append(dict(case=path.name.removesuffix('.pt.zst'),last=last,
                                   hands=list(cd.shape),base_edges=edges,
                                   edge_hand_work=edges*max(cd.shape)))
        candidates.sort(key=lambda v:v['edge_hand_work'],reverse=True)
        (OUT/a.output).write_text(json.dumps(candidates,indent=2))
        note(kind='inventory',largest=candidates[:10],positions=len(candidates));return
    retained_attacks=[]
    if a.prime_attacker:
        topo,mean,_=load_opening_mean(Path('artifacts/pbs_own_d1_20261119/preserved_openings/GSG'))
        hybrid=Opponent55('artifacts/reference_hybrid152k/average_policy')
        attack=model_attack(d,t,c,hybrid,topo,mean,0)
        state=loadz(FOLDER/'prefixes/GSG_SHORT_p1_0010.pt.zst')
        finished=finish(search,attack,state,gsg=True)
        assert finished['done']
        reference=json.loads((FOLDER/'records/GSG_SHORT_p1_0010.json').read_text())
        assert finished['actions']==reference['actions']
        np.testing.assert_allclose(finished['score'],reference['score'],atol=1e-12,rtol=0)
        np.testing.assert_allclose(finished['controls'],reference['controls'],atol=1e-12,rtol=0)
        retained_attacks.append(attack)
        note(kind='attacker_primed', engines=len(attack.population.suffix.engines),
             allocated_gib=torch.cuda.memory_allocated()/2**30,
             reserved_gib=torch.cuda.memory_reserved()/2**30, saved_score_parity=True)
    if a.release_scratch:
        from scripts.run_pbs_repair_campaign import release_model_workspaces
        search.before_prepare=lambda:release_model_workspaces(retained_attacks)
    records = []
    for case in a.cases:
        state, path = state_for(case)
        root = state['history']
        last, actor = root.bit_length()-1, root.bit_count()%2
        x, y = (state[k].to(d.device) for k in ('x', 'y'))
        note(kind='input', case=case, source=path, history=str(root), last=last,
             actor=actor, plies=root.bit_count(), support=[int((z>0).sum()) for z in (x,y)])
        for repeat in range(a.repeat):
            torch.cuda.reset_peak_memory_stats()
            tick = time.perf_counter()
            note(kind='begin', case=case, repeat=repeat, draw=a.draw)
            got = search.sampled_block(last, actor, x, y, search.budget(last,2048), a.draw)
            torch.cuda.synchronize()
            result = dict(case=case, repeat=repeat, seconds=time.perf_counter()-tick,
                          edges=got['tree'].e, hands=got['metrics']['hands'],
                          peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                          peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
            for rows in got['policy']+got['belief']:
                assert torch.isfinite(rows).all()
            records.append(result)
            note(kind='sample_ready', **result)
            del got
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            result['released_allocated_gib']=torch.cuda.memory_allocated()/2**30
            note(kind='released', allocated_gib=result['released_allocated_gib'],
                 reserved_gib=torch.cuda.memory_reserved()/2**30)
    target = OUT/a.output
    target.write_text(json.dumps(dict(passed=True, records=records), indent=2))
    note(kind='complete', path=str(target))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cases', nargs='+', default=['H152_p1_0010', 'GSG_SHORT_p1_0010'])
    parser.add_argument('--draw', type=int, default=1)
    parser.add_argument('--repeat', type=int, default=1)
    parser.add_argument('--prime-attacker', action='store_true')
    parser.add_argument('--release-scratch', action='store_true')
    parser.add_argument('--output', default='probe.json')
    parser.add_argument('--inventory', action='store_true')
    main(parser.parse_args())
