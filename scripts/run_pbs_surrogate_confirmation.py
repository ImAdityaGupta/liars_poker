"""Independent scoring against unchanged defenders; never run original query solves.

Freeze the saved full-D1 decisions before confirmation. Unknown histories use
the declared prefix-exact/hybrid-suffix attacker. The scorer's private draw and
joint hand distribution are not passed to either attacker's decision function.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs55_runtime import Opponent55
from scripts.pbs_surrogate_attacker import SurrogatePopulation,load_opening_mean,CachedAttack
from scripts.pbs_block_response_service import BlockD1
from scripts.pbs_general_d1_eval import finish
from scripts.pbs_general_block_response import clear
from scripts.pbs_matrix_extension import prepare_legacy,make_agent
from scripts.pbs_gsg_search import GSGSearch
from scripts.run_pbs_surrogate_audit import SOURCE,OUT,open_db,read,summary
from scripts.run_pbs30 import atomic_json
from scripts.pbs_d1_precision import save_state

CONTEXT={}


def event(**v):
    v.update(CONTEXT);v.update(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),running=True)
    atomic_json(OUT/'confirmation_status.json',v)
    atomic_json(SOURCE/'optimization_status.json',dict(v,kind='cheap_attacker_confirmation'))
    with (OUT/'confirmation_events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)


def digest_decisions(db):
    digest=hashlib.sha256();n=0
    for hid,data in db.execute("SELECT hid,data FROM block_arrays WHERE kind='decision' ORDER BY hid"):
        digest.update(hid.encode());digest.update(data);n+=1
    return dict(count=n,sha256=digest.hexdigest())


def prefix_gate(state,attacker,db):
    """Prove reuse is valid before looking at the scored suffix/outcome."""
    # Finished states with <=3 actions also are untouched independent prefixes.
    assert len(state['actions'])<=3,'Not an untouched scoring prefix'
    h=0;worst=0.
    for actor,a in enumerate(state['actions']):
        if actor%2!=state['seat']:
            old=read(db,'decision',h);assert old is not None
            new=attacker.choices([h])[0]
            assert np.array_equal(new,old[0]),('Earlier attacker changed',h)
            # Equality of all hands, not merely the scoring trajectory's hand.
            if h in attacker.q:
                mask=np.isfinite(old[1]);worst=max(worst,float(np.abs(attacker.q[h][mask]-old[1][mask]).max()))
        if a==0:break
        h|=1<<(a-1)
    return dict(passed=True,actions=len(state['actions']),max_q_error=worst)


def publish():
    result={}
    modes=set(('cached','surrogate','short16','short64','refined64','refinedfull','refined4','refined8'))
    modes.update(p.name for p in (OUT/'confirm').glob('*') if p.is_dir())
    for mode in sorted(modes):
        result[mode]={}
        for tag in ('HALF0','GSG','A011'):
            records=[json.loads(p.read_text()) for p in (OUT/'confirm'/mode/tag/'records').glob('*.json')]
            ss={}
            for seat in (0,1):
                r=[v for v in records if v['seat']==seat]
                if r:
                    ss[str(seat)]=dict(primary=summary([v['score']+v['controls'][1] for v in r]),
                        raw=summary([v['score'] for v in r]),seconds=sum(v['seconds'] for v in r),
                        cached_hits=sum(v['cached_hits'] for v in r),fallback_queries=sum(v['fallback_queries'] for v in r),
                        suffix_blocks=sum(v['blocks'] for v in r))
                    if all('opening_corrected' in v for v in r):ss[str(seat)]['opening_corrected']=summary([v['opening_corrected'] for v in r])
            if len(ss)==2:
                p,q=ss['0']['primary'],ss['1']['primary'];radius=((p['ci95'][1]-p['mean'])**2+(q['ci95'][1]-q['mean'])**2)**.5
                gap=1-p['mean']-q['mean'];ss['gap']=dict(mean=gap,ci95=[gap-radius,gap+radius])
            result[mode][tag]=ss
    atomic_json(OUT/'confirmation_results.json',result);return result


def run_tag(tag,a,d,t,c,hybrid):
    global CONTEXT
    CONTEXT=dict(target=tag,attacker=a.attacker);event(stage='loading_exact_opening')
    topo,mean,meta=load_opening_mean(SOURCE/'preserved_openings'/tag)
    agent=GSGSearch(d,t,log=event) if tag=='GSG' else make_agent(tag,d,t,c,{'H152':'artifacts/reference_hybrid152k/average_policy'})
    attacks=[];dbs=[];gates=[]
    beliefs=None
    if a.attacker in ('refined4','refined8'):
        assert tag=='A011'
        belief_dir=Path(getattr(a,'beliefs_dir',None) or OUT)
        assert json.loads((belief_dir/'sparse_belief_gate.json').read_text())['passed']
        beliefs=torch.load(belief_dir/'A011_sparse_construction_beliefs.pt',map_location='cpu',weights_only=False)
    prefix_controls=json.loads((OUT/'exact_prefix_controls.json').read_text()) if (OUT/'exact_prefix_controls.json').exists() else None
    uses_short=a.attacker.startswith(('short','refined'))
    if uses_short:
        from scripts.pbs_ragged_reply import ShortReplySuffix
        from scripts.pbs_half_call_baseline import HalfCallValue
        net=HalfCallValue(d,t,c).eval();net.zero_residual=True
    for seat in (0,1):
        short_updates=int(a.attacker[5:]) if a.attacker.startswith('short') else 64
        suffix=ShortReplySuffix(d,t,net,hybrid,topo,mean,updates=short_updates) if uses_short else hybrid
        pop=SurrogatePopulation(d,t,suffix,seat,topo,mean);fallback=BlockD1(pop)
        db=open_db(tag,seat);dbs.append(db)
        attack=CachedAttack(fallback,SOURCE/tag/f'queries_p{seat+1}.sqlite') if a.attacker=='cached' else fallback
        if a.attacker.startswith('refined'):
            from scripts.pbs_refined_attacker import RefinedAttack
            attack=RefinedAttack(fallback,tag,c,top=4,updates=64 if a.attacker=='refined64' else 0,log=event,beliefs=beliefs,
                particle_ids=range(0,8,2) if a.attacker=='refined4' else None,query_batch=getattr(a,'query_batch',1))
        attacks.append(attack)
        for i in range(a.start,a.stop):
            state=torch.load(SOURCE/tag/'states'/f'p{seat+1}_{i:04d}.pt',map_location='cpu',weights_only=False)
            gate=prefix_gate(state,fallback,db);gate.update(seat=seat,index=i);gates.append(gate)
        event(stage='prefix_reuse_verified',seat=seat,count=a.stop-a.start)
    label=a.attacker+(f'_batch{a.query_batch}' if getattr(a,'query_batch',1)>1 else '')
    folder=OUT/'confirm'/label/tag;folder.mkdir(parents=True,exist_ok=True)
    method='frozen_cached_d1_with_prefix_exact_hybrid_fallback' if a.attacker=='cached' else 'prefix_exact_hybrid_surrogate_d1'
    if a.attacker.startswith('short'):method=f'prefix_exact_{a.attacker}_first_boundary_reply_hybrid_afterwards'
    if a.attacker.startswith('refined'):method=f'prefix_exact_short64_top4_{a.attacker}_target_queries_final_opening_beliefs_hybrid_afterwards'
    if beliefs is not None:method=f'prefix_exact_short64_top4_{a.attacker}_canonical_target_queries_construction_beliefs_hybrid_afterwards'
    receipt=dict(method=method,query_batch=getattr(a,'query_batch',1),
        target=tag,range=[a.start,a.stop],decisions=[digest_decisions(db) for db in dbs],prefix_gates=gates,
        scoring='unchanged canonical target, independent saved prefix draws, exact joint hand integration, reply CV coefficient 1')
    receipt['code_sha256']={name:hashlib.sha256(Path('scripts',name).read_bytes()).hexdigest() for name in
        ('run_pbs_surrogate_confirmation.py','pbs_surrogate_attacker.py','pbs_ragged_reply.py','pbs_refined_attacker.py','pbs_general_d1_eval.py')}
    previous=folder/'manifest.json'
    if previous.exists():
        old=json.loads(previous.read_text());lo,hi=old['range'];old_path=folder/f'manifest_{lo}_{hi}.json'
        if not old_path.exists():atomic_json(old_path,old)
    atomic_json(folder/f'manifest_{a.start}_{a.stop}.json',receipt)
    atomic_json(folder/'manifest.json',receipt)
    for i in range(a.start,a.stop):
        for seat in [int(v) for v in a.seats.split(',')]:
            CONTEXT=dict(target=tag,attacker=a.attacker,seat=seat,index=i)
            rid=f'p{seat+1}_{i:04d}';path=folder/'records'/(rid+'.json')
            if path.exists():continue
            event(stage='scoring_trajectory');attack=attacks[seat]
            hits0=getattr(attack,'hits',0);miss0=getattr(attack,'misses',0);queries0=len(attack.population.probs)
            state=torch.load(SOURCE/tag/'states'/(rid+'.pt'),map_location='cpu',weights_only=False)
            checkpoint=folder/'resume'/(rid+'.pt')
            if checkpoint.exists():state=torch.load(checkpoint,map_location='cpu',weights_only=False)
            started=time.perf_counter();before=state['blocks']
            result=finish(agent,attack,state,gsg=tag=='GSG',log=event,checkpoint=lambda s:save_state(checkpoint,s))
            record=dict(target=tag,seat=seat,index=i,score=result['score'],controls=result['controls'],actions=result['actions'],
                seconds=time.perf_counter()-started,blocks=result['blocks']-before,plies=result['plies'],
                cached_hits=getattr(attack,'hits',0)-hits0,fallback_queries=getattr(attack,'misses',0)-miss0,
                behavior_queries=len(attack.population.probs)-queries0)
            if hasattr(attack,'records'):
                record['refinements']=attack.records.copy();attack.records.clear()
            if prefix_controls:
                ctrl=prefix_controls[tag][str(seat)]
                record['opening_corrected']=record['score']+record['controls'][1]+ctrl['expected']-ctrl['values'][str(i)]
            path.parent.mkdir(parents=True,exist_ok=True);atomic_json(path,record);publish();event(stage='trajectory_complete',**{k:v for k,v in record.items() if k not in CONTEXT})
            clear(agent);gc.collect();torch.cuda.empty_cache()
    for db,old in zip(dbs,receipt['decisions']):assert digest_decisions(db)==old,'Original attacker changed during frozen confirmation'
    for db in dbs:db.close()
    event(stage='target_complete');del attacks,agent,mean,topo,meta;gc.collect();torch.cuda.empty_cache()


def main(a):
    if a.wait_pid:
        while Path(f'/proc/{a.wait_pid}').exists():time.sleep(5)
    OUT.mkdir(exist_ok=True,parents=True);d,t,c=setup();prepare_legacy()
    hybrid=Opponent55('artifacts/reference_hybrid152k/average_policy')
    for tag in a.tags.split(','):run_tag(tag,a,d,t,c,hybrid)
    event(stage='confirmation_complete');publish()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tags',default='GSG,A011,HALF0')
    p.add_argument('--start',type=int,default=32);p.add_argument('--stop',type=int,default=48)
    p.add_argument('--attacker',choices=['cached','surrogate','short16','short64','refined64','refinedfull','refined4','refined8'],default='cached')
    p.add_argument('--seats',default='1,0');p.add_argument('--wait-pid',type=int)
    p.add_argument('--query-batch',type=int,default=1);p.add_argument('--beliefs-dir');main(p.parse_args())
