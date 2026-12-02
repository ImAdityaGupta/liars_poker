"""Paired held-out diagnostics, clustered by history, including actual ranges."""
import json
import numpy as np
import torch
from scripts.run_pbs_context_research import OUT,setup,dataset,atomic,event,clean
from scripts.pbs_bayesian_leaf import BayesianLeaf,LeafSolve,profile_values
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue


@torch.no_grad()
def run():
    d,t,c,original=setup();base=(original.call_utility+original.correction).clamp(-1,1)
    # Independent two-type example: own beliefs must change the best response.
    td=torch.ones(2,2,device=d.device);tx=d.new_tensor([[.9,.1],[.1,.9]]);ty=torch.full_like(tx,.5)
    exact=-td[None].expand(2,-1,-1).clone()
    mode=d.new_tensor([[1.,1.],[-1.,-1.]])
    matrices=torch.stack((mode,-mode))[None].expand(2,-1,-1,-1).clone()
    solver=LeafSolve(exact,matrices,tx,ty,td,updates=1024)
    pa,pb=solver.solve(exact,matrices,tx,ty)
    toy,detail=profile_values(exact,matrices,tx,ty,td,pa,pb,torch.zeros(2,device=d.device,dtype=torch.long),True)
    torch.testing.assert_close(toy[:,:2],d.new_tensor([[-1.,1.],[1.,-1.]]),atol=.005,rtol=0)
    assert float(detail['gap'].max())<.005
    toy_result=dict(passed=True,acting_values=toy[:,:2].cpu().tolist(),gap=detail['gap'].cpu().tolist())
    del solver;clean()
    data=dataset(d,OUT/'broader_data/rows.pt');data.pop('expanded');raw={};summary={};own_range={}
    for name in ('original','dense_aux0','game_aux0','game_aux1'):
        if name=='original':net=original
        else:
            item=torch.load(OUT/'matched_bayesian'/f'{name}_seed261126.pt',map_location=d.device,weights_only=False)
            net=BayesianLeaf(d,t,base,updates=128) if item['kind']=='game' else ChoiceMatrixValue(d,t)
            net.load_state_dict(item['state']);net.eval().requires_grad_(False)
        raw[name]={};summary[name]={};own_range[name]={}
        for source,ds in data.items():
            rows=[]
            for ix in ds.valid.split(128):
                if name.startswith('game'):
                    pred,detail=net.predict(ds.last[ix],ds.x[ix],ds.y[ix],ds.actor[ix],details=True)
                    gaps=detail['gap'].cpu().tolist()
                else:pred=net.predict(ds.last[ix],ds.x[ix],ds.y[ix],ds.actor[ix]);gaps=[0]*len(ix)
                err=pred-ds.target[ix]
                squared=(err.square()*ds.posterior[ix]).sum(1).cpu().tolist()
                heads=(err.square()*ds.posterior[ix]).view(-1,2,len(d)).sum(-1)*2
                act=heads.gather(1,ds.actor[ix,None]).flatten().cpu().tolist()
                opp=heads.gather(1,1-ds.actor[ix,None]).flatten().cpu().tolist()
                for k,j in enumerate(ix.cpu().tolist()):
                    r=ds.rows[j]
                    rows.append(dict(history=str(r['history']),variant=r.get('variant',0),actor=int(r['actor']),
                        ply=int(r['history']).bit_count(),last=int(r['last']),mse=squared[k],actor_mse=act[k],other_mse=opp[k],inner_gap=gaps[k]))
            raw[name][source]=rows
            groups={'all':rows,'encountered':[r for r in rows if r['variant']==0],
                'perturbed':[r for r in rows if r['variant']!=0]}
            groups.update({f'ply{p}':[r for r in rows if r['ply']==p] for p in sorted({r['ply'] for r in rows})})
            summary[name][source]={k:dict(n=len(v),rmse=np.mean([r['mse'] for r in v])**.5,
                actor_rmse=np.mean([r['actor_mse'] for r in v])**.5,other_rmse=np.mean([r['other_mse'] for r in v])**.5,
                inner_gap_mean=np.mean([r['inner_gap'] for r in v]),inner_gap_max=max(r['inner_gap'] for r in v)) for k,v in groups.items() if v}
            if source in ('range_panel','fresh'):
                families={}
                for j in ds.valid.cpu().tolist():families.setdefault(str(ds.rows[j]['history']),{})[ds.rows[j]['variant']]=j
                pairs=[]
                for v in families.values():
                    if 0 not in v:continue
                    s=ds.rows[v[0]]['actor'];variant=1 if s==0 else 2
                    if variant in v:pairs.append((v[0],v[variant]))
                ia,ib=torch.tensor(pairs,device=d.device).unbind(1);s=ds.actor[ia];h=len(d)
                def acting(z):return torch.where(s[:,None]==0,z[:,:h],z[:,h:])
                def predict(ix):return net.predict(ds.last[ix],ds.x[ix],ds.y[ix],ds.actor[ix])
                p0,p1=acting(predict(ia)),acting(predict(ib))
                t0,t1=acting(ds.target[ia]),acting(ds.target[ib])
                w0,w1=acting(ds.posterior[ia])*2,acting(ds.posterior[ib])*2
                # Opponent factors are exactly unchanged in these pairs.
                other0=torch.where(s[:,None]==0,ds.y[ia],ds.x[ia]);other1=torch.where(s[:,None]==0,ds.y[ib],ds.x[ib])
                torch.testing.assert_close(other0,other1,atol=2e-7,rtol=2e-6)
                delta=t1-t0;pd=p1-p0;w=(w0+w1)*.5
                floor=.5*((w0*w1/(w0+w1).clamp_min(1e-30))*delta.square()).sum(1).mean()
                own_range[name][source]=dict(pairs=len(pairs),teacher_change_rmse=float((delta.square()*w).sum(1).mean().sqrt()),
                    predicted_change_rmse=float((pd.square()*w).sum(1).mean().sqrt()),
                    change_error_rmse=float(((pd-delta).square()*w).sum(1).mean().sqrt()),
                    minimum_actor_rmse_for_own_range_invariant_values=float(floor.sqrt()))
                if name in ('original','dense_aux0'):assert float(pd.abs().max())<3e-6
        if name!='original':
            if hasattr(net,'clear'):net.clear()
            del net;clean()
    paired={};rng=np.random.default_rng(261126)
    for name in ('game_aux0','game_aux1'):
        paired[name]={}
        for source in data:
            a=raw['dense_aux0'][source];b=raw[name][source]
            for group in ('all','encountered'):
                by_history={}
                for ra,rb in zip(a,b):
                    assert (ra['history'],ra['variant'])==(rb['history'],rb['variant'])
                    if group=='encountered' and ra['variant']!=0:continue
                    by_history.setdefault(ra['history'],[]).append((ra['mse'],rb['mse']))
                values=np.array([np.mean(v,axis=0) for v in by_history.values()])
                ids=rng.integers(len(values),size=(10000,len(values)))
                boot=np.sqrt(values[ids].mean(1));diff=boot[:,1]-boot[:,0]
                paired[name][source+'/'+group]=dict(histories=len(values),rmse_difference=float(np.sqrt(values.mean(0))[1]-np.sqrt(values.mean(0))[0]),
                    ci95=np.quantile(diff,[.025,.975]).tolist())
    result=dict(summary=summary,paired_vs_matched_dense=paired,own_range_sensitivity=own_range,toy_game=toy_result,rows=raw,
        interpretation='History-clustered paired bootstrap on saved labels. Negative difference favors two-sided game. Reused research holdouts, not a new confirmatory test or policy score. Game predictions use 128 inner updates to check 64-update fitting stability.')
    atomic(OUT/'bayesian_holdout.json',result);event(stage='bayesian_holdout_audited',paired=paired)


if __name__=='__main__':run()
