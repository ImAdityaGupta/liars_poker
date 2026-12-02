"""Bounded exact-prefix integration; all unexpanded probability remains a tail.

Small-mass nodes are retained for conditional sampling, never discarded.
"""
import argparse,time,json
from pathlib import Path
import numpy as np
import torch
from scripts.pbs_six_frontier_study import OUT,SOURCE,save,atomic,event

class Rows:
    def __init__(self,opening,device):self.opening=opening;self.device=device
    def covers(self,history):return self.opening.covers(history)
    def rows(self,histories):return torch.stack([self.opening.rows(h) for h in histories]).to(self.device).double()


def opponent(panel,ps):
    if panel in ('H152','2x2_50','G0','G50','G100'):
        from scripts.six_frontier_references import load
        return load(panel,ps[0].search.d,ps[0].search.t)
    if panel=='source2580':
        from scripts.evaluate_six_frontier import cached_players
        d,t,net,reference,ident=cached_players(SOURCE,'source2580')
        return reference,ident,4
    from scripts.pbs_minraise_d1 import MinRaiseD1
    n=int(panel[1:])
    return [MinRaiseD1(ps[1],n),MinRaiseD1(ps[0],n)],None,n

@torch.no_grad()
def integrate(seconds=120,min_mass=1e-5,max_ply=6,panels=('N0','N2'),prefix_tag='',source=SOURCE,tag='six2580'):
    from scripts.evaluate_six_frontier import cached_players
    from scripts.pbs_exact_opening import ExactOpening
    d,t,net,ps,identity=cached_players(source,tag);opening=ps[0].opening.plan;results=[]
    for panel in panels:
        reference,reference_identity,_=opponent(panel,ps)
        panel_identity=dict(identity,opponent=reference_identity) if reference_identity else identity
        for seat in (0,1):
            folder=OUT/'exact'/prefix_tag/panel/f'p{seat}'
            if (folder/'complete.json').exists():
                old=json.loads((folder/'complete.json').read_text())
                assert old['identity']==panel_identity,'Prefix destination belongs to a different policy'
                results.append(old);continue
            if reference_identity is not None:
                from scripts.pbs_exact_fixed import FixedRows,FixedOpening
                blocks=[None,None];blocks[seat]=ps[seat].opening;blocks[1-seat]=reference[1-seat].opening
                worker=FixedOpening(FixedRows(blocks,d.device),d,t,seat,batch=8)
            else:worker=ExactOpening(Rows(opening,d.device),d,t,seat,prefix=int(panel[1:]),batch=8)
            result=worker.integrate(lambda r:event(stage='exact_prefix',panel=panel,seat=seat,**r),
                max_seconds=seconds,min_mass=min_mass,max_ply=max_ply)
            if reference_identity is not None:
                result['fixed_opponent_nodes']=result.pop('d1_nodes')
                result['method']='Two frozen policy blocks; no attacker optimization'
            # Verify actual D1 choices independently at sampled integrated nodes.
            from scripts.pbs_sog_stable_d1 import StableActualD1
            br=StableActualD1(ps[seat]);checked=0
            for history,reach,choice in worker.probes:
                if reference_identity is not None:break
                got=br.tensor_probabilities([history],1-seat)[0].argmax(-1).cpu()
                assert torch.equal(got,choice),(panel,seat,history,int((got!=choice).sum()))
                checked+=1
            rows=[dict(history=r.history,mass=r.mass,x=r.x.cpu(),y=r.y.cpu()) for r in worker.frontier]
            save(folder/'frontier.pt',rows)
            result.update(panel=panel,seat=seat,identity=panel_identity,policy=tag,probe_choices_checked=checked,
                max_seconds=seconds,min_mass=min_mass,max_ply=max_ply)
            atomic(folder/'complete.json',result);results.append(result)
    atomic(OUT/'exact'/prefix_tag/'report.json',results)

@torch.no_grad()
def rescore(panel='N0',n=64,batch=8,prefix_tag='',source=SOURCE,tag='six2580'):
    from scripts.evaluate_six_frontier import cached_players
    from scripts.pbs_minraise_d1 import MinRaiseD1
    from scripts.pbs_frozen_matches import evaluate
    from scripts.pbs_matrix_action_control import MatrixActionControl
    d,t,net,ps,ident=cached_players(source,tag);control=MatrixActionControl(t,net.experts)
    reference,reference_identity,panel_seed=opponent(panel,ps)
    policies={tag:ps,panel:reference}
    if reference_identity:ident=dict(ident,opponent=reference_identity)
    for seat in (0,1):
        folder=OUT/'exact'/prefix_tag/panel/f'p{seat}';meta=json.loads((folder/'complete.json').read_text())
        assert meta['identity']==ident,'Exact prefix and conditional target identities differ'
        frontier=torch.load(folder/'frontier.pt',weights_only=False)
        masses=np.array([r['mass'] for r in frontier],dtype=np.float64);tail=masses.sum()
        if tail<=1e-15:
            atomic(folder/'score.json',dict(panel=panel,seat=seat,n=0,win_percent=100*meta['win_contribution'],
                ci95=[100*meta['win_contribution']]*2,tail_mass=tail,exact=True));continue
        masses/=tail
        # Deterministic baseline for each conditional start, used only in scoring.
        baseline=np.empty(len(frontier));groups={}
        for i,r in enumerate(frontier):groups.setdefault((r['history'].bit_count()%2,r['history'].bit_length()-1),[]).append(i)
        for (actor,last),ids in groups.items():
            for begin in range(0,len(ids),64):
                ii=ids[begin:begin+64]
                x,y=[torch.stack([frontier[i][key] for i in ii]).to(device=d.device,dtype=torch.float64) for key in ('x','y')]
                w=d.double()[None]*x[:,:,None]*y[:,None,:];w/=w.sum((1,2),keepdim=True)
                if actor:w=w.transpose(1,2)
                values=torch.stack(((w*control.call[last]).sum(2),
                    (w*control.modes[last,0]).sum(2),(w*control.modes[last,1]).sum(2)),1)
                utility=values.max(1).values.sum(1)
                baseline[ii]=((1+utility*(1 if seat==actor else -1))/2).cpu().numpy()
        mean=float(masses@baseline)
        chosen=np.random.default_rng(202612010720+panel_seed*10009+seat*100003).choice(len(frontier),size=n,p=masses)
        saved={i:json.loads(path.read_text()) for i in range(n)
            if (path:=folder/f'records/{i:06d}.json').exists()}
        def publish():
            # Work is grouped by depth for speed. Only the completed contiguous
            # IID prefix is a representative cohort; never average whichever
            # shallow/easy trajectories happened to finish first.
            complete=0
            while complete in saved:complete+=1
            if complete<2:return
            residual=np.array([saved[i]['controlled']-saved[i]['start_baseline'] for i in range(complete)])
            win=meta['win_contribution']+tail*(mean+residual.mean())
            se=tail*residual.std(ddof=1)/np.sqrt(complete)
            atomic(folder/'score.json',dict(panel=panel,seat=seat,policy=tag,n=complete,
                requested=n,completed_residuals=len(saved),win_percent=100*win,
                ci95=[100*(win-1.96*se),100*(win+1.96*se)],tail_mass=tail,
                exact_terminal_win=meta['win_contribution'],frontier_control_mean=mean,
                conditional_residual_std=float(residual.std(ddof=1)),
                cohort_note='Only the completed contiguous IID prefix is scored.'))
        publish()
        tasks=[];starts={}
        for i,fidx in enumerate(chosen):
            path=folder/f'records/{i:06d}.json'
            if path.exists():continue
            row=dict(left=tag,right=panel,seat=seat,index=i,seed=202612010721+seat*1000003+i*1009)
            tasks.append(row);starts[i]=frontier[fidx]
        def record(row):
            i=row['index'];row.update(frontier_index=int(chosen[i]),start_baseline=float(baseline[chosen[i]]))
            atomic(folder/f'records/{i:06d}.json',row)
            saved[i]=row;publish()
        for depth in sorted({starts[row['index']]['history'].bit_count() for row in tasks}):
            same=[row for row in tasks if starts[row['index']]['history'].bit_count()==depth]
            for begin in range(0,len(same),batch):
                chunk=same[begin:begin+batch]
                evaluate(chunk,policies,d,t,control,record,lambda **v:event(panel=panel,seat=seat,**v),
                    initial=[starts[row['index']] for row in chunk])
        assert all(i in saved for i in range(n))
        publish()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['integrate','score']);p.add_argument('--seconds',type=float,default=120)
    p.add_argument('--min-mass',type=float,default=1e-5);p.add_argument('--max-ply',type=int,default=6)
    p.add_argument('--panel',default='N0');p.add_argument('--games',type=int,default=64);p.add_argument('--prefix-tag',default='')
    p.add_argument('--source',type=Path,default=SOURCE);p.add_argument('--tag',default='six2580');a=p.parse_args()
    if a.task=='integrate':integrate(a.seconds,a.min_mass,a.max_ply,(a.panel,),a.prefix_tag,a.source,a.tag)
    else:rescore(a.panel,a.games,prefix_tag=a.prefix_tag,source=a.source,tag=a.tag)
