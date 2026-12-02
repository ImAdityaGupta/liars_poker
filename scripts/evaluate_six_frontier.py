"""Batched frozen-snapshot scoring with durable later-plan caches."""
import argparse,time,math,json,gc
from pathlib import Path
import numpy as np
import torch
from scripts.pbs_six_frontier_study import ROOT,OUT,SOURCE,atomic,event

class ZeroControls:
    names=['none']
    def baselines(self,histories,joint,actual,probabilities,columns,legal,last,actor,defender):
        # Exact immediate-call control, cheap and independent of action sampling.
        v=torch.full((*probabilities.shape,1),.5,device=joint.device,dtype=torch.float64)
        good=(last>=0).nonzero().flatten()
        if len(good):
            holds=self.truth[:,:,last[good]].permute(2,0,1).double()
            wins=torch.where((defender[good]!=actor)[:,None,None],holds,1-holds)
            like=actual[good,0].double();mass=joint[good]*(like[:,:,None] if actor==0 else like[:,None,:])
            v[good,0,0]=(mass*wins).sum((1,2))/probabilities[good,0].clamp_min(1e-300)
        return v

def cached_players(source=SOURCE,tag='six2580'):
    from scripts.pbs_checkpoint_policy import players
    from scripts.pbs_paged_policy import PagedPolicy
    from scripts.pbs_regularized_gadget import RegularizedBlock
    from scripts.pbs_sog_committed import save_plan
    from scripts.pbs_match_policies import lazy_plan
    from scripts.pbs_direct_checkpoint import digest
    d,t,net,ps=players(source,progress=lambda v:event(stage='later_search',policy=tag,**v))
    ident=dict(manifest=digest(ps[0].opening.plan.folder/'manifest.json'),recipe=ps[0].opening.plan.manifest['policy']['later_recipe'])
    cache_tag=f"six{ps[0].opening.plan.metrics['updates']}"
    if Path(source).resolve()!=SOURCE.resolve():cache_tag+='_'+ident['manifest'][:12]
    class Cached(PagedPolicy):
        @torch.no_grad()
        def block(self,history):
            if self.opening.covers(history):return self.opening
            anchor=history^(1<<(history.bit_length()-1));folder=OUT/f'plan_cache/{cache_tag}/p{self.seat}/{anchor}'
            if anchor not in self.blocks and (folder/'complete.json').exists():
                assert json.loads((folder/'complete.json').read_text())['identity']==ident
                self.blocks[anchor]=RegularizedBlock(lazy_plan(folder,lambda **v:None),self.seat)
            before=self.solves;result=super().block(history)
            if self.solves>before and not (folder/'complete.json').exists():
                save_plan(folder,result.plan,ident)
            return result
    opening=ps[0].opening.plan;opening.cached_chunks=32
    ps=[Cached(p.search,p.seat,opening,max_blocks=16) for p in ps]
    return d,t,net,ps,ident

def summary(folder,n,tag):
    pools=[]
    for s in (0,1):
        pools.append({r['index']:r for p in (folder/'records').glob(f'p{s}_*.json') for r in [json.loads(p.read_text())]})
    complete=0
    while complete<n and all(complete in q for q in pools):complete+=1
    scores=[]
    for q in pools:
        a=np.array([q[i]['controlled'] for i in range(complete)])
        mean=float(a.mean()) if complete else None;se=float(a.std(ddof=1)/np.sqrt(complete)) if complete>1 else None
        scores.append(dict(n=complete,win_percent=100*mean if mean is not None else None,
            ci95=None if se is None else [100*(mean-1.96*se),100*(mean+1.96*se)]))
    result=dict(policy=tag,requested=n,completed=[len(p) for p in pools],n=complete,scores=scores,
        estimator='exact private-hand integration + fixed action controls',ci_note='normal approximation; tiny cohorts exploratory')
    if complete>1:
        means=[s['win_percent'] for s in scores];half=math.hypot(*[(s['ci95'][1]-s['ci95'][0])/2 for s in scores])
        result.update(balanced=sum(means)/2,balanced_ci95=[sum(means)/2-half/2,sum(means)/2+half/2],
            gap_pp=100-sum(means),gap_ci95=[100-sum(means)-half,100-sum(means)+half])
    atomic(folder/'result.json',result);return pools

@torch.no_grad()
def run(panels,n,batch=8,controls=256,source=SOURCE,tag='six2580'):
    from scripts.pbs_frozen_matches import evaluate
    from scripts.pbs_minraise_d1 import MinRaiseD1
    from scripts.pbs_sog_stable_d1 import StableActualD1
    d,t,net,ps,ident=cached_players(source,tag);torch.set_num_threads(4)
    class Policies:
        def __init__(self):self.players={tag:ps}
        def __getitem__(self,k):return self.players[k]
    policies=Policies();base=[StableActualD1(p) for p in ps]
    for num in (0,2):policies.players[f'N{num}']=[MinRaiseD1(ps[1],num,base=base[1]),MinRaiseD1(ps[0],num,base=base[0])]
    control=ZeroControls();control.truth=t;control.names=['exact_call_neutral_raise_v2']
    if controls<0:
        from scripts.pbs_matrix_action_control import MatrixActionControl
        control=MatrixActionControl(t,net.experts)
    if controls>0 or 'H152' in panels:
        from scripts.pbs55_runtime import Opponent55
        hybrid=Opponent55(ROOT/'artifacts/reference_hybrid152k/average_policy');policies.players['H152']=[hybrid,hybrid]
    if controls>0:
        from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
        control=HybridRolloutControls(hybrid,t,counts=(controls,),seed=2026120103,inference_rows=16384)
    if '2x2_50' in panels:
        from scripts.pbs_match_policies import lazy_plan
        from scripts.pbs_final_engine import FinalSearch
        from scripts.pbs_regularized_gadget import RegularizedPolicy
        folder=ROOT/'artifacts/pbs_sog_learning_lab_20261121/continuation_games_20261126/final/opening'
        plan=lazy_plan(folder,lambda **v:event(**v))
        # Same frozen bank as the checkpoint; compare identity before sharing it.
        from scripts.pbs_continuation_game_engine import ContinuationGameBank
        bank=torch.load(folder.parent.parent/'fit512/game/model.pt',map_location=d.device,weights_only=False)
        fixed_net=ContinuationGameBank(d,t,bank['experts']);fixed_net.requires_grad_(False)
        search=FinalSearch(d,t,fixed_net,alpha=.5,updates=1024,extra_edges=65536,passes=4,selection_updates=16,
            max_depth=8,terminal_cutoff=10,progress=lambda v:event(stage='later_search',policy='2x2_50',**v))
        policies.players['2x2_50']=[RegularizedPolicy(search,s,plan.block(s),max_blocks=16) for s in (0,1)]
    pools={name:summary(OUT/f'eval/{tag}/{name}',n,tag) for name in panels}
    def record(row):
        name=row['right'];s=row['seat'];i=row['index'];folder=OUT/f'eval/{tag}/{name}'
        row.update(checkpoint_identity=ident,controls_count=controls)
        atomic(folder/f'records/p{s}_{i:06d}.json',row);pools[name][s][i]=row
        summary(folder,n,tag)
    start=time.perf_counter()
    for begin in range(0,n,batch):
        for name in panels:
            tasks=[dict(left=tag,right=name,seat=s,index=i,seed=2026120103+['2x2_50','H152','N0','N2'].index(name)*10000019+s*1000003+i*1009)
                for s in (0,1) for i in range(begin,min(begin+batch,n)) if i not in pools[name][s]]
            if not tasks:continue
            event(stage='evaluation_cohort',policy=tag,opponent=name,begin=begin,count=len(tasks),requested_per_seat=n)
            if controls>0:control.generator.manual_seed(2026120103+begin*101+['2x2_50','H152','N0','N2'].index(name)*1009)
            timing=evaluate(tasks,policies,d,t,control,record,lambda **v:event(**v))
            event(stage='cohort_complete',policy=tag,opponent=name,**timing)
    atomic(OUT/f'eval/{tag}/timing.json',dict(seconds=time.perf_counter()-start,panels=panels,n=n))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--panels',nargs='+',default=['N0','N2']);p.add_argument('--games',type=int,default=8);p.add_argument('--batch',type=int,default=8);p.add_argument('--controls',type=int,default=256);p.add_argument('--source',type=Path,default=SOURCE);p.add_argument('--tag',default='six2580');a=p.parse_args()
    run(a.panels,a.games,a.batch,a.controls,a.source,a.tag)
