"""Saved first-handoff study. Construction never sees the scoring posterior."""
import argparse,copy,gc,json,os,sys,time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs55_runtime import Opponent55
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_ragged_reply import ShortReplySuffix
from scripts.pbs_surrogate_attacker import SurrogatePopulation,load_opening_mean
from scripts.pbs_block_response_service import BlockD1
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs30_range_eval import action_marginal,condition_action
from scripts.pbs_matrix_extension import prepare_legacy,make_agent
from scripts.pbs_gsg_search import GSGSearch
from scripts.pbs_repair_search import RepairSearch
from scripts.pbs_recursive_growth import FullHandRows,synchronize
from scripts.pbs_general_d1_eval import TensorRows,play
from scripts.pbs_d1_precision import save_state
from scripts.run_pbs30 import atomic_json

SOURCE=Path('artifacts/pbs_own_d1_20261119')
OLD=Path('artifacts/pbs_surrogate_20261120')
OUT=Path('artifacts/pbs_repair_20261120')
REPORT=Path('docs/experiments/showdown_rank6/2026-11-20_04-20-00_gsg_handoff_repair.md')
ARMS={
 'half512':dict(updates=512),
 'half2048':dict(updates=2048),
 'half_avg512':dict(updates=512,average_leaves=True),
 'neural512':dict(updates=512,learned=True),
 'neural2048':dict(updates=2048,learned=True),
 'neural_avg512':dict(updates=512,learned=True,average_leaves=True),
 'neural_avg2048':dict(updates=2048,learned=True,average_leaves=True),
 'protect512':dict(updates=512,support='protect_opponent'),
 'full512':dict(updates=512,support='full'),
 'half_floor10':dict(updates=512,opponent_floor=.1),
 'half_floor50':dict(updates=512,opponent_floor=.5),
}


def event(**v):
    OUT.mkdir(parents=True,exist_ok=True)
    v.update(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    atomic_json(OUT/'status.json',v)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)


def publish():
    rows=[json.loads(p.read_text()) for p in (OUT/'diagnostic').glob('*.json')
          if not p.name.startswith(('smoke_','topology_'))]
    groups={}
    for r in rows:groups.setdefault(r['arm'],[]).append(r)
    text=['## Live matched-root results','',
          'Root action diagnostics on saved attacked handoffs. These are **not whole-game win rates**.',
          'The one-response column assumes the opponent calls every new raise; it is a local diagnostic only.','',
          '| Arm | Roots | Mean CALL probability | One-response diagnostic | Seconds/root |',
          '|---|---:|---:|---:|---:|']
    for arm,rr in groups.items():
        m=lambda k:sum(r[k] for r in rr)/len(rr)
        text.append(f"| {arm} | {len(rr)} | {100*m('call_probability'):.2f}% | {100*m('immediate_or_raise_then_call'):.2f}% | {m('seconds'):.1f} |")
    if REPORT.exists():
        old=REPORT.read_text(encoding='utf8').split('<!-- live-repair -->')[0]
        REPORT.write_text(old+'<!-- live-repair -->\n\n'+'\n'.join(text)+'\n',encoding='utf8')
    atomic_json(OUT/'diagnostic_results.json',dict(rows=rows,arms=list(groups)))


def make_attack(d,t,c):
    topo,mean,_=load_opening_mean(SOURCE/'preserved_openings/GSG')
    hybrid=Opponent55('artifacts/reference_hybrid152k/average_policy')
    net=HalfCallValue(d,t,c).eval();net.zero_residual=True
    suffix=ShortReplySuffix(d,t,net,hybrid,topo,mean,updates=64)
    return BlockD1(SurrogatePopulation(d,t,suffix,0,topo,mean)),topo


@torch.no_grad()
def extract(d,t,c):
    path=OUT/'handoffs.pt'
    if path.exists():return torch.load(path,map_location='cpu',weights_only=False)
    event(kind='extract_loading_opening')
    attack,topo=make_attack(d,t,c);items=[]
    for p in sorted((OLD/'confirm/short64/GSG/records').glob('p1_*.json')):
        r=json.loads(p.read_text());actions=r['actions']
        if len(actions)<5 or actions[3]==0:continue
        h=sum(1<<(v-1) for v in actions[:3]);root=h|(1<<(actions[3]-1))
        if topo.route(0,root)[2]!=root:continue
        state=torch.load(SOURCE/'GSG/states'/f"p1_{r['index']:04d}.pt",map_location='cpu',weights_only=False)
        assert state['history']==h and not state['done']
        columns,p,b=state['remaining'][h];columns=torch.as_tensor(columns,device=d.device)
        choice=torch.as_tensor(attack.choices([h])[0],device=d.device)
        actual=(choice[None,None]==columns[None,:,None]).float()
        joint=state['joint'].to(d.device);prob=action_marginal(joint,actual,1);prob/=prob.sum(1,keepdim=True)
        rng=np.random.default_rng();rng.bit_generator.state=state['rng']
        selected=min(int(np.searchsorted(prob[0].cpu().numpy().cumsum(),rng.random())),len(columns)-1)
        assert int(columns[selected])==actions[3]
        joint=condition_action(joint,actual[:,selected].double(),1)
        state.update(history=root,joint=joint.cpu(),y=valid_range(state['y'].to(d.device)*b[:,selected].to(d.device)).cpu(),
                     rng=rng.bit_generator.state,actions=actions[:4],index=r['index'])
        state.pop('remaining',None)
        # We did not apply this last action's control correction. Preserve root
        # states for conditional diagnosis only, not whole-game CV reuse.
        state['controls']=[0.,0.]
        items.append(state)
        event(kind='extract_handoff',index=r['index'],completed=len(items))
    save_state(path,items);event(kind='handoffs_saved',count=len(items),bytes=path.stat().st_size)
    del attack,topo;gc.collect();torch.cuda.empty_cache()
    return items


@torch.no_grad()
def run_case(state,name,d,t,net,smoke=False):
    arm=dict(ARMS[name]);updates=arm.pop('updates');learned=arm.pop('learned',False)
    opponent_floor=arm.pop('opponent_floor',0.)
    if smoke:updates=8
    root=state['history'];last=root.bit_length()-1;x,y=state['x'].to(d.device),state['y'].to(d.device)
    if opponent_floor:y=(1-opponent_floor)*valid_range(y)+opponent_floor*torch.ones_like(y)/y.shape[-1]
    folder=OUT/'diagnostic';folder.mkdir(exist_ok=True)
    topopath=folder/f"topology_{state['index']}.json"
    if not topopath.exists():
        original=GSGSearch(d,t,log=lambda **v:event(index=state['index'],arm=name,**v))
        engine,_,_,_,metrics=original.prepare(last,0,x,y)
        atomic_json(topopath,metrics);del engine,original;gc.collect();torch.cuda.empty_cache()
    extensions=json.loads(topopath.read_text())['extensions']
    search=RepairSearch(d,t,net=net if learned else None,**arm,updates=updates,leaf_chunk=4096)
    synchronize(d.device);started=time.perf_counter()
    engine,cx,cy,mapping,metrics=search.prepare(last,0,x,y,extensions=extensions)
    # Linear average at the root exactly integrates all private sampled
    # iterations; no pointwise downstream average is deployed here.
    engine.stream(cx,cy,updates,{},lambda *v:None,
                  log=lambda **v:event(index=state['index'],arm=name,**v))
    synchronize(d.device);seconds=time.perf_counter()-started
    edge=engine.tree.seat_edges[0][engine.tree.parents[0]==0]
    rows=FullHandRows(engine.tree,engine.average(),mapping,d,t,x,y).rows(edge)[0]
    columns=engine.tree.column[edge]
    joint=state['joint'][0].to(d.device);own=joint.sum(1)
    actions=(rows.double()*own[None]).sum(1)
    payoff=torch.stack([1-t[:,:,last] if int(a)==0 else t[:,:,int(a)-1] for a in columns])
    one_reply=float((payoff.double()*joint[None]*rows.double()[:,:,None]).sum())
    assumed=d.double()*y.double();assumed/=assumed.sum(1,keepdim=True).clamp_min(1e-300)
    call=1-t[:,:,last].double()
    record=dict(index=state['index'],arm=name,updates=updates,learned=learned,seconds=seconds,
                root=str(root),last=last,edges=metrics['edges'],hands=metrics['hands'],
                support=metrics['support'],average_leaves=metrics['average_leaves'],opponent_floor=opponent_floor,
                discarded_internal=metrics['discarded_mass'][0],
                discarded_actual=1-float(joint[mapping['p1']][:,mapping['p2']].sum()),
                call_probability=float(actions[columns==0].sum()),
                call_actual=float((joint*call).sum()),call_assumed=float((own*(assumed*call).sum(1)).sum()),
                immediate_or_raise_then_call=one_reply,
                root_action_marginal={str(int(a)):float(p) for a,p in zip(columns,actions)},
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    path=folder/f"{'smoke_' if smoke else ''}{state['index']}_{name}.json";atomic_json(path,record)
    event(kind='case_complete',**record);publish()
    del engine,search,rows;gc.collect();torch.cuda.empty_cache()


def main(a):
    OUT.mkdir(exist_ok=True,parents=True);d,t,c=setup()
    states=extract(d,t,c)
    if a.extract_only:return
    prepare_legacy();agent=make_agent('A011',d,t,c,{'H152':'artifacts/reference_hybrid152k/average_policy'})
    net=agent.search.net;net.eval();net.requires_grad_(False)
    byid={s['index']:s for s in states}
    if a.indices=='pilot':
        remaining=sorted(set(byid)-{42,54});np.random.default_rng(20261120).shuffle(remaining)
        chosen=[42,54]+remaining[:4]
    else:chosen=[int(v) for v in a.indices.split(',')] if a.indices else sorted(byid)
    atomic_json(OUT/'handoff_manifest.json',dict(available=[dict(index=i,last=s['history'].bit_length()-1) for i,s in byid.items()],
                                               diagnostic_indices=chosen))
    for i in chosen:
        for name in a.arms.split(','):
            path=OUT/'diagnostic'/f"{'smoke_' if a.smoke else ''}{i}_{name}.json"
            if not path.exists():run_case(byid[i],name,d,t,net,a.smoke)
    event(kind='diagnostic_complete',indices=chosen,arms=a.arms)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--extract-only',action='store_true')
    p.add_argument('--smoke',action='store_true');p.add_argument('--indices',default='42,54')
    p.add_argument('--arms',default=','.join(ARMS));main(p.parse_args())
