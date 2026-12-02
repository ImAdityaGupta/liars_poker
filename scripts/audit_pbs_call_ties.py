"""Diagnose whether a CALL envelope destabilizes independently solved labels."""
import torch
from types import SimpleNamespace
from scripts.run_pbs_context_research import OUT,setup,read,atomic,event
from scripts.pbs_large_search import LargeChoiceSearch
from scripts.pbs_teacher_payoff_matrix import extract


@torch.no_grad()
def examine(d,t,original,rows,matrix):
    # This is a numerical audit, not a fitting dataset. Four-row probes need
    # not contain both folds, so do not instantiate the split-enforcing loader.
    ds=SimpleNamespace(
        x=torch.stack([r['x'] for r in rows]).to(d),
        y=torch.stack([r['y'] for r in rows]).to(d),
        actor=torch.tensor([r['actor'] for r in rows],device=d.device),
        last=torch.tensor([r['last'] for r in rows],device=d.device),
        target=torch.stack([torch.cat((r['v0'],r['v1'])) for r in rows]).to(d))
    ds.x/=ds.x.sum(1,keepdim=True);ds.y/=ds.y.sum(1,keepdim=True)
    post=torch.cat((ds.x*(ds.y@d.T),ds.y*(ds.x@d)),1)
    ds.posterior=post/post.sum(1,keepdim=True)
    h=len(d)
    own=torch.where(ds.actor[:,None]==0,ds.x,ds.y);other=torch.where(ds.actor[:,None]==0,ds.y,ds.x)
    ma=(other@d.T).clamp_min(1e-30);mb=(own@d).clamp_min(1e-30)
    call=original.call_utility[ds.last]
    qa=(matrix*d*other[:,None]).sum(-1)/ma
    qc=(call*d*other[:,None]).sum(-1)/ma
    w=own*ma;w/=w.sum(1,keepdim=True)
    def values(m):
        a=(m*d*other[:,None]).sum(-1)/ma;b=-(m*d*own[:,:,None]).sum(1)/mb
        return torch.cat((torch.where(ds.actor[:,None]==0,a,b),torch.where(ds.actor[:,None]==0,b,a)),1)
    def metrics(m):
        v=values(m);err=(v-ds.target).square()*ds.posterior
        ea=err[:,:h].sum(1);eb=err[:,h:].sum(1)
        actor=torch.where(ds.actor==0,ea,eb)*2;opponent=torch.where(ds.actor==0,eb,ea)*2
        return dict(rmse=float(err.sum(1).mean())**.5,actor_rmse=float(actor.mean())**.5,opponent_rmse=float(opponent.mean())**.5)
    out=dict(rows=len(rows),raw=metrics(matrix),thresholds=[])
    for tol in (0.,1e-6,1e-5,1e-4,.001,.01):
        use=(qa>=qc-tol)
        m=torch.where(use[:,:,None],matrix,call)
        out['thresholds'].append(dict(tolerance=tol,call_mass=float(((~use)*w).sum(1).mean()),**metrics(m)))
    # Minimal bounded row lift makes this particular teacher profile feasible
    # as a continuation option at its generating PBS. It is data processing,
    # not a proposed deployed rule depending on the true private hand.
    out['projected']=[]
    for margin in (.0001,.001,.01):
        goal=torch.minimum(torch.ones_like(qc),qc+margin)
        mix=((goal-qa)/(1-qa).clamp_min(1e-10)).clamp(0,1)
        m=matrix+(1-matrix)*mix[:,:,None]
        qm=(m*d*other[:,None]).sum(-1)/ma
        wrapped=torch.where((qm>=qc)[:,:,None],m,call)
        out['projected'].append(dict(margin=margin,mean_lift=float(((qm-qa)*w).sum(1).mean()),**metrics(wrapped)))
    return out


@torch.no_grad()
def run():
    d,t,c,original=setup();rows=[];matrices=[];folder=OUT/'dense_supervision'
    for name in read(folder/'manifest.json')['files']:
        b=torch.load(folder/name,map_location='cpu',weights_only=False);rows+=b['rows'];matrices.append(b['matrices'])
    result=dict(saved_float16=examine(d,t,original,rows,torch.cat(matrices).to(d)))
    # Two fresh small batches distinguish storage rounding from the underlying
    # finite-iteration teacher profile. Save only scalar diagnostics.
    result['fresh_float32']=[]
    for actor in (0,1):
        options=[r for r in rows if r['actor']==actor and 15<=r['last']<=40]
        anchor=options[len(options)//2];items=[r for r in options if r['last']==anchor['last']][:4]
        x=torch.stack([r['x'] for r in items]).to(d);y=torch.stack([r['y'] for r in items]).to(d)
        q=LargeChoiceSearch(d,t,original,updates=512,extra_edges=16384,passes=2,selection_updates=16).solve(items[0]['history'],x,y)
        matrix,_=extract(q,original)
        masses=(y@d.T,x@d)
        new=[dict(r,v0=(q.values[0][i,0]/masses[0][i].clamp_min(1e-30)).cpu(),v1=(q.values[1][i,0]/masses[1][i].clamp_min(1e-30)).cpu()) for i,r in enumerate(items)]
        if actor:matrix=-matrix.transpose(1,2)
        item=dict(actor=actor,last=anchor['last'],float32=examine(d,t,original,new,matrix),rounded=examine(d,t,original,new,matrix.half().float()))
        result['fresh_float32'].append(item)
        atomic(OUT/'call_tie_audit.json',result);event(stage='call_tie_audit',completed=actor+1,requested=2)
        del q,matrix
    atomic(OUT/'queue.json',dict(stage='complete',note='Finite supervision and near-tie audits complete; all results preserved.'))
    event(stage='call_tie_audit_complete')


if __name__=='__main__':
    assert read(OUT/'queue.json').get('stage')=='complete'
    run()
