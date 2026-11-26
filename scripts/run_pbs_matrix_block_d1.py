"""Resumable own-D1 for the exact frozen policy tested against H152 on 23 Nov."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import numpy as np
import torch
from scripts.control_pbs_leaf_study import atomic,utc
from scripts.pbs_matrix_block_d1 import MatrixD1Search,MatrixPopulation,MatrixScoringRows,MatrixPacketRows,observe_matrix,pack_rows
from scripts.pbs_general_block_response import Packet
from scripts.pbs_general_d1_eval import initial,play,PacketRows
from scripts.pbs_sog_stable_d1 import StableBlockD1
from scripts.pbs_block_response_service import BlockQueryStore
from scripts.pbs_gsg_eval import linear_draw
from scripts.pbs_d1_precision import save_state,file_sha

LAB=ROOT/'artifacts/pbs_sog_learning_lab_20261121'
OUT=LAB/'matrix_block_d1_20261124'
PREVIOUS=LAB/'matrix_blocks_20261123/block_M_H152'
SOURCE=LAB/'matrix_fit_review_20261122/projected_payoff.pt'
CONTEXT={}
REPORT=ROOT/'docs/experiments/showdown_rank6/2026-11-23_20-00-00_call_matrix_block_resolver.md'


def event(**kwargs):
    row={'utc':utc(),**CONTEXT,**kwargs};atomic(OUT/'status.json',row)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)


def setup(a):
    from scripts.benchmark_pbs_block_d1 import setup as base
    from scripts.pbs_sog_learning_lab import model
    d,t,c=base();state=torch.load(SOURCE,map_location='cpu',weights_only=False)
    net=model(d,t,c,'matrix_choice',state=state['model']).requires_grad_(False);net.prepare()
    search=MatrixD1Search(d,t,net,updates=a.updates,leaf_chunk=4096,log=event)
    return search


def stats(values):
    if not values:return None
    z=np.array(values);mean=float(z.mean());half=1.96*float(z.std(ddof=1))/math.sqrt(len(z)) if len(z)>1 else None
    return dict(n=len(z),win_percent=100*mean,ci95=None if half is None else [100*(mean-half),100*(mean+half)])


def publish(folder,games):
    records=[json.loads(p.read_text()) for p in sorted((folder/'records').glob('*.json'))]
    scores={};curves={}
    for seat in (0,1):
        indexed={r['index']:r for r in records if r['seat']==seat}
        n=0
        while n in indexed:n+=1
        ordered=[indexed[i] for i in range(n)]
        values=[r['score']+r['controls'][1] for r in ordered]
        scores[f'P{seat+1}']=stats(values)
        if values:
            scores[f'P{seat+1}']['raw']=stats([r['score'] for r in ordered])
            scores[f'P{seat+1}']['hybrid_control']=stats([r['score']+r['controls'][0] for r in ordered])
        curves[f'P{seat+1}']=[stats(values[:n]) for n in range(2,len(values)+1)]
    both=all(scores.values());gap=100-sum(s['win_percent'] for s in scores.values()) if both else None
    half=math.hypot(*[(s['ci95'][1]-s['ci95'][0])/2 for s in scores.values()]) if both and all(s['ci95'] for s in scores.values()) else None
    result=dict(utc=utc(),scores=scores,gap=gap,gap_ci=None if half is None else [gap-half,gap+half],
        curves=curves,requested=games,metric='own_D1_gap_with_eight_past_particles',
        ci_scope='Scoring noise only; excludes finite past-particle approximation',
        complete=both and all(s['n']>=games for s in scores.values()))
    atomic(folder/'result.json',result)
    return result


def log_result(result):
    """Small, explicit automatic checkpoints in the experiment's own report."""
    def cell(s):
        if not s:return 'Pending'
        ci=s['ci95']
        return f"{s['win_percent']:.3f}%"+(f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else '')
    a,b=result['scores']['P1'],result['scores']['P2']
    gap=result['gap'];ci=result['gap_ci']
    with REPORT.open('a',encoding='utf8') as f:
        f.write('\n\n### Own-D1 scoring checkpoint — '+utc()+'\n\n')
        f.write('| Policy | P1 trajectories | P1 win, 95% CI | P2 trajectories | P2 win, 95% CI | Gap, 95% CI |\n')
        f.write('|---|---:|---:|---:|---:|---:|\n')
        g='Pending' if gap is None else f'{gap:.3f}pp'+(f' [{ci[0]:.3f}, {ci[1]:.3f}]' if ci else '')
        f.write(f"| Frozen CALL/M blocks, own D1 | {a['n'] if a else 0} | {cell(a)} | {b['n'] if b else 0} | {cell(b)} | {g} |\n\n")
        f.write('All current iterates integrated; eight independent past particles. '
                'Confidence intervals cover scoring noise only. '+('Completed panel.' if result['complete'] else 'Provisional panel.')+'\n')


def jobs(a):
    result=[]
    for i in range(a.games):
        for seat in (0,1):
            seed=a.seed+10000000+seat*1000003+i*1009
            draw=linear_draw(np.random.default_rng(seed+97531),a.updates)
            result.append(dict(seat=seat,index=i,seed=seed,draw=draw,id=f'p{seat+1}_{i:04d}'))
    return result


@torch.no_grad()
def bench(a):
    from scripts.benchmark_pbs_block_d1 import rows
    search=setup(a);results=[];search.canonical_batch=0
    for last in (8,35,55):
        _,x,y=rows(last,32,search.d.device)
        for batch in (1,8,32):
            search.clear();torch.cuda.empty_cache();began=time.perf_counter()
            packet=observe_matrix(search,last,0,x[:batch],y[:batch],torch.full((batch,),a.updates))
            elapsed=time.perf_counter()-began
            row=dict(last=last,batch=batch,updates=a.updates,seconds=elapsed,seconds_per_pbs=elapsed/batch)
            results.append(row);event(stage='benchmark',**row)
            atomic(OUT/'benchmark.json',results)
        search.clear()
    # Real-size float32 numerical parity over a complete later budget.
    search.updates=512;search.canonical_batch=8
    _,x,y=rows(35,2,search.d.device)
    batch=observe_matrix(search,35,0,x,y,torch.tensor([251,511]))
    errors={}
    for i,draw in enumerate((251,511)):
        solo=observe_matrix(search,35,0,x[i:i+1],y[i:i+1],torch.tensor([draw]))
        for name in ('mean','sampled','belief'):
            aa,bb=getattr(batch,name)[i],getattr(solo,name)[0]
            err=float((aa-bb).abs().max());errors[name]=max(errors.get(name,0),err)
            torch.testing.assert_close(aa,bb,atol=0,rtol=0)
    atomic(OUT/'batch_parity.json',dict(passed=True,updates=512,canonical_batch=8,errors=errors));search.clear()


@torch.no_grad()
def score(a):
    from scripts.pbs55_runtime import Opponent55
    from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
    search=setup(a);d,t=search.d,search.t
    smoke=a.updates!=4096
    revision=hashlib.sha256(Path(__file__).read_bytes()+(ROOT/'scripts/pbs_matrix_block_d1.py').read_bytes()).hexdigest()[:8]
    folder=OUT/(f'smoke_{revision}' if smoke else 'block_M_ownD1');folder.mkdir(exist_ok=True)
    prior=json.loads((PREVIOUS/'config.json').read_text())
    assert prior['engine_digest']==file_sha(ROOT/'scripts/pbs_matrix_blocks.py'),'Played policy implementation changed'
    assert prior['digest']==hashlib.sha256(search.net.call_payoff.cpu().numpy().tobytes()).hexdigest()
    identity=dict(target='CALL/M A011 blocks from 23 Nov',source_digest=prior['digest'],
        policy_engine=prior['engine_digest'],updates=a.updates,particles=a.particles,seed=a.seed,
        evaluator=file_sha(Path(__file__)),adapter=file_sha(ROOT/'scripts/pbs_matrix_block_d1.py'),
        depth=prior['depth'],gadget=False,current_iterates='all linearly weighted with own reach',
        canonical_later_batch=8,
        past_iterates='independent stratified particles',scoring='independent private draws per whole block',
        controls='one-reply coefficient1 primary; 256-rollout hybrid control reported separately')
    manifest=folder/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())==identity,'Frozen D1 identity changed'
    else:atomic(manifest,identity)
    atomic(folder/'request.json',dict(games=a.games,batch=a.batch))
    alljobs=jobs(a)
    if all((folder/'records'/(j['id']+'.json')).exists() for j in alljobs):
        publish(folder,a.games);event(stage='complete',candidate=folder.name);return
    if shutil.disk_usage(OUT).free<22*2**30:raise RuntimeError('Need 22 GiB for resumable opening and draw bank')
    rng=np.random.default_rng(a.seed)
    u=(np.arange(a.particles)+rng.random(a.particles))/a.particles;rng.shuffle(u)
    draws=torch.from_numpy(np.searchsorted(np.arange(1,a.updates+1).cumsum()/(a.updates*(a.updates+1)/2),u)+1)
    tr=search.tree(-1,0);topo=search.topology(-1,0)
    event(stage='loading_saved_opening_mean',candidate=folder.name,updates=a.updates)
    original=None
    if not smoke:
        original=torch.load(PREVIOUS/'opening_checkpoint.pt',map_location='cpu',weights_only=False,mmap=True)
        assert int(original['counter'])==4096
        mean=pack_rows(tr,original['sums'])/(4096*4097/2)
    else:
        x=d.new_full((1,len(d)),1/len(d))
        mean=observe_matrix(search,-1,0,x,x,torch.tensor([a.updates])).mean
        search.clear()
    sampled=torch.empty(a.particles,tr.e,len(d),dtype=d.dtype)
    belief=torch.empty_like(sampled)
    bank=Packet(topo,mean,sampled,belief,tuple(range(tr.e)),0.,True)
    stores=[BlockQueryStore(folder/f'queries_p{s+1}.sqlite',dict(**identity,seat=s)) for s in (0,1)]
    attackers=[StableBlockD1(MatrixPopulation(search,s,bank,draws,particles=a.particles,
        seed=a.seed,batch=a.batch,store=stores[s],log=lambda **kw:event(stage='attacker_queries',candidate=folder.name,**kw))) for s in (0,1)]
    hybrid=Opponent55('artifacts/reference_hybrid152k/average_policy')
    controls=HybridRolloutControls(hybrid,t,counts=(256,),seed=a.seed+200000003,inference_rows=65536)
    requests={}
    for p,draw in enumerate(draws.tolist()):
        path=folder/'particles'/f'{p:02d}.pt'
        if path.exists():
            part=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
            sampled[p].copy_(part['sampled'][0]);belief[p].copy_(part['belief'][0]);del part
        else:requests.setdefault(draw,dict(particles=[],jobs=[]))['particles'].append(p)
    for j in alljobs:
        if not (folder/'states'/(j['id']+'.pt')).exists() and not (folder/'records'/(j['id']+'.json')).exists():
            requests.setdefault(j['draw'],dict(particles=[],jobs=[]))['jobs'].append(j)
    if requests:
        e=search.engine(-1,0,1);x=d.new_full((1,len(d)),1/len(d))
        cp=folder/'opening_checkpoint.pt'
        resume=torch.load(cp,map_location='cpu',weights_only=False,mmap=True) if cp.exists() else None
        if resume is not None:assert min(requests)>int(resume['counter']),'Missing already-consumed opening data'
        def consume(it,items,p,b):
            if items['particles']:
                pp,bb=pack_rows(tr,p),pack_rows(tr,b)
                for particle in items['particles']:
                    sampled[particle].copy_(pp[0]);belief[particle].copy_(bb[0])
                    save_state(folder/'particles'/f'{particle:02d}.pt',dict(draw=it,sampled=pp,belief=bb))
            rows=MatrixScoringRows(tr,p,b,topo)
            for j in items['jobs']:
                controls.generator.manual_seed(j['seed']+70000000)
                state=play(search,attackers[j['seat']],initial(d,j['seat'],j['seed']),rows,0,controls,stop_ply=3)
                state.update(job=j,opening_draw=it)
                assert all(att.population.observations==0 for att in attackers),'Opening prefix requested a descendant solve'
                save_state(folder/'states'/(j['id']+'.pt'),state)
            event(stage='opening_samples',candidate=folder.name,update=it,updates=a.updates,
                finished=len(list((folder/'states').glob('*.pt'))),total=2*a.games)
        e.stream(x,x,a.updates,requests,consume,raw_beliefs=True,resume=resume,
            checkpoint=lambda state:save_state(cp,state),checkpoint_every=512,
            log=lambda **kw:event(stage='opening',candidate=folder.name,**kw))
        if original is not None:
            for got,expected in zip(e.sums,original['sums']):
                torch.testing.assert_close(got.cpu(),expected,atol=0,rtol=0)
            atomic(folder/'opening_replay_verified.json',dict(utc=utc(),exact=True,source=str(PREVIOUS/'opening_checkpoint.pt')))
        search.clear();del e,resume
    del original;gc.collect();torch.cuda.empty_cache()
    event(stage='scoring',candidate=folder.name,requested=a.games,particles=a.particles)
    # A complete game is checkpointed at every block; scoring draws remain independent.
    for j in alljobs:
        record=folder/'records'/(j['id']+'.json')
        if record.exists():continue
        CONTEXT.update(seat=j['seat'],index=j['index'])
        path=folder/'states'/(j['id']+'.pt');state=torch.load(path,map_location='cpu',weights_only=False)
        began=time.perf_counter();attack=attackers[j['seat']]
        if state.get('remaining') and not state['done']:
            state=play(search,attack,state,controls=controls);save_state(path,state)
        while not state['done']:
            root=state['history'];last=root.bit_length()-1;actor=root.bit_count()%2
            rng=np.random.default_rng();rng.bit_generator.state=state['rng']
            draw=linear_draw(rng,search.budget(last));state['rng']=rng.bit_generator.state
            packet=observe_matrix(search,last,actor,state['x'],state['y'],torch.tensor([draw]),moments=False)
            # Spill the sampled rows; attacker solves may reuse the same workspace.
            state=play(search,attack,state,MatrixPacketRows(packet,d.device),root,controls);state['blocks']+=1
            save_state(path,state)
        row=dict(**j,score=state['score'],controls=state['controls'],actions=state['actions'],
            plies=state['plies'],blocks=state['blocks'],seconds=time.perf_counter()-began)
        record.parent.mkdir(exist_ok=True);atomic(record,row)
        result=publish(folder,a.games)
        event(stage='evaluation',candidate=folder.name,seat=j['seat'],completed=result['scores'][f'P{j["seat"]+1}']['n'],
            requested=a.games,score=result['scores'][f'P{j["seat"]+1}'],gap=result['gap'],gap_ci=result['gap_ci'],
            seconds=row['seconds'])
        if j['index']%8==7 and j['seat']==1:
            if not smoke:log_result(result)
            search.clear();gc.collect();torch.cuda.empty_cache()
    for store in stores:store.close()
    event(stage='complete',candidate=folder.name,**{k:v for k,v in publish(folder,a.games).items() if k not in ('utc','complete','curves')})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['score','bench'],default='score')
    p.add_argument('--updates',type=int,default=4096);p.add_argument('--games',type=int,default=128)
    p.add_argument('--particles',type=int,default=8);p.add_argument('--batch',type=int,default=8)
    p.add_argument('--seed',type=int,default=2026112401);a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if a.mode=='score':assert a.batch<=8,'Attacker and scorer use the same fixed eight-row CUDA shape'
    try:
        with torch.no_grad():{'score':score,'bench':bench}[a.mode](a)
    except BaseException:
        event(stage='failed',error=traceback.format_exc());raise
