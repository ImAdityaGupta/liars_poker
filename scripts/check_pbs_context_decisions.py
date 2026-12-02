"""GPU parity, cost and held-out root decisions before full policy promotion."""
import argparse
import time
import torch
from scripts.run_pbs_context_research import OUT,event,atomic,setup,clean
from scripts.run_pbs_m_structure import SOURCE
from scripts.pbs_context_m import ContextM,load_context,check_model
from scripts.pbs_context_engine import ContextEngine
from scripts.pbs_range_m_engine import RangeChoiceEngine
from scripts.pbs_large_choice import LargeChoiceEngine
from scripts.pbs_large_tree import LargeTree
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
from scripts.pbs_m_refit import MatrixData


@torch.no_grad()
def checks(d,t,c,base):
    result=[];last=t.shape[-1]-7
    for actor in (0,1):
        for kind in ('global4','row2'):
            net=ContextM(d,t,base,kind).to(d.device).eval().requires_grad_(False)
            # Exactly equal stored experts reduce to the static payoff.
            net.experts.copy_(base[:,None].expand_as(net.experts));net.prepare()
            fixed=ChoiceMatrixValue(d,t);fixed.correction.copy_(base-fixed.call_utility);fixed.prepare()
            net.experts.copy_((fixed.call_utility+fixed.correction).clamp(-1,1)[:,None]);net.prepare()
            x=torch.rand(2,len(d),device=d.device);x/=x.sum(1,keepdim=True)
            y=torch.rand_like(x);y/=y.sum(1,keepdim=True)
            tr=LargeTree(t.shape[-1],last,actor,d.device,2,[])
            ee=[];profiles=[]
            for cls,model,graph in [(LargeChoiceEngine,fixed,True),(ContextEngine,net,False),(ContextEngine,net,True)]:
                e=cls(tr,d,t,2,net=model,graph=graph);e.compile(x,y);e.advance(16)
                p,r,v,b=e.inspect();profiles.append(([z.clone() for z in p],[z[:,0].clone() for z in v]));e.close();ee.append(e)
            for current in profiles[1:]:
                for a,b in zip(profiles[0][1],current[1]):torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)
            for a,b in zip(profiles[1][0],profiles[2][0]):torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-4)
            result.append(dict(kind=kind,actor=actor,value_max_error=max(float((a-b).abs().max()) for a,b in zip(profiles[0][1],profiles[2][1]))))
            del ee,profiles,net,fixed,tr,e,p,r,v,b;clean()
    atomic(OUT/'engine_checks.json',dict(passed=True,checks=result));event(stage='engine_checks_passed',checks=result)


@torch.no_grad()
def reference_row(d,t,net,row):
    from scripts.pbs_large_search import LargeChoiceSearch
    x=row['x'][None].to(d);y=row['y'][None].to(d);s=row['actor']
    q=LargeChoiceSearch(d,t,net,updates=1024,extra_edges=16384,passes=2,selection_updates=16).solve(row['history'],x,y)
    leaf=q.e.leaves(q.reach,s) if len(q.e.tree.boundary) else None
    _,v=q.e.backup(q.p,q.reach,s,leaf)
    edges=torch.arange(int(q.e.tree.offsets[0]),int(q.e.tree.offsets[0]+q.e.tree.degrees[0]),device=d.device)
    local=q.e.tree.local[edges];mass=(y@d.T,x@d)[s]
    output=dict(row,root_q=(v[:,local].transpose(1,2)/mass[:,:,None].clamp_min(1e-30))[0].cpu(),
        root_policy=q.p[s][:,local].transpose(1,2)[0].cpu(),root_columns=q.e.tree.column[edges].cpu())
    del q,v,leaf;clean();return output


@torch.no_grad()
def run():
    d,t,c,original=setup();base=(original.call_utility+original.correction).clamp(-1,1)
    checks(d,t,c,base)
    rows=torch.load(OUT/'range_rows.pt',map_location='cpu',weights_only=False)
    ds=MatrixData(d,rows)
    # Different histories, original encountered ranges, held out from all fits.
    selected=[rows[int(i)] for i in ds.valid.cpu().tolist() if rows[int(i)]['variant']==0]
    selected=sorted(selected,key=lambda r:(r['last'],r['actor']))[:16]
    cache=OUT/'decision_references.pt'
    if cache.exists():selected=torch.load(cache,map_location='cpu',weights_only=False)
    else:
        selected=[r if 'root_q' in r else reference_row(d,t,original,r) for r in selected]
        torch.save(selected,cache)
    arms=[('original',None)]+[(name,OUT/'multirange'/f'{name}.pt') for name in
        ('dense','dense_aux','ranges_aux','global4_aux','row2_aux')]
    arms += [('focus_'+name,OUT/'range_focus'/f'{name}.pt') for name in ('dense_aux','row2_aux')]
    result={};all_rows=[]
    for name,path in arms:
        net=original if path is None else load_context(path,d,t,c)
        cls=ContextEngine if isinstance(net,ContextM) else RangeChoiceEngine if getattr(net,'kind',None)=='ranges' else LargeChoiceEngine
        scores=[];began=time.perf_counter()
        for i,row in enumerate(selected):
            tr=LargeTree(t.shape[-1],row['last'],row['actor'],d.device,2,[])
            x=row['x'][None].to(d);y=row['y'][None].to(d);s=row['actor']
            e=cls(tr,d,t,net=net,graph=True);e.compile(x,y);e.advance(512)
            p=e.average()[s];edges=torch.arange(int(tr.offsets[0]),int(tr.offsets[0]+tr.degrees[0]),device=d.device)
            assert torch.equal(tr.column[edges].cpu(),row['root_columns'])
            root=p[0,tr.local[edges]].T;rq=row['root_q'].to(d);rp=row['root_policy'].to(d)
            own,other=(x,y) if s==0 else (y,x)
            weights=(own*(other@d.T))[0];weights/=weights.sum()
            score=dict(arm=name,history=str(row['history']),last=row['last'],actor=s,
                teacher_gap=row['local_gap'],
                root_regret=float(((rq.max(1).values-(root*rq).sum(1))*weights).sum()),
                teacher_root_regret=float(((rq.max(1).values-(rp*rq).sum(1))*weights).sum()),
                value_vs_teacher_root=float((((root-rp)*rq).sum(1)*weights).sum()))
            scores.append(score);all_rows.append(score);event(stage='local_decision',completed=i+1,requested=len(selected),**score)
            e.close();del e,tr,p;clean()
        result[name]=dict(rows=len(scores),mean_root_regret=sum(r['root_regret'] for r in scores)/len(scores),
            mean_value_vs_teacher_root=sum(r['value_vs_teacher_root'] for r in scores)/len(scores),seconds=time.perf_counter()-began)
        atomic(OUT/'local_comparison.json',dict(summary=result,rows=all_rows,
            interpretation='One-step root deviation against a frozen deeper-search profile. Not whole-game exploitability.'))
        if path is not None:del net;clean()
    event(stage='local_comparison_complete',summary=result)


if __name__=='__main__':
    import traceback
    try:run()
    except BaseException:event(stage='failed',error=traceback.format_exc());raise
