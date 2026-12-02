"""Data feasibility and generalization audit; no changes to teacher labels."""
import torch
from scripts.run_pbs_context_research import OUT,dataset,setup,atomic,event
from scripts.pbs_context_m import load_context


@torch.no_grad()
def run():
    d,t,c,base=setup();data=dataset(d);h=len(d);result={}
    for name,ds in data.items():
        groups={}
        for split,ids in [('train',ds.train),('heldout_history',ds.valid)]:
            floors=[];bad=[];all_err=[];massbad=[]
            for ix in ids.split(128):
                own=torch.where(ds.actor[ix,None]==0,ds.x[ix],ds.y[ix])
                other=torch.where(ds.actor[ix,None]==0,ds.y[ix],ds.x[ix])
                qc=torch.bmm(base.call_utility[ds.last[ix]]*d,other[:,:,None]).squeeze(-1)/(other@d.T).clamp_min(1e-30)
                ta=torch.where(ds.actor[ix,None]==0,ds.target[ix,:h],ds.target[ix,h:])
                floor=(qc-ta).clamp_min(0).square()
                wa=torch.where(ds.actor[ix,None]==0,ds.weights[ix,:h],ds.weights[ix,h:])
                pa=torch.where(ds.actor[ix,None]==0,ds.posterior[ix,:h],ds.posterior[ix,h:])
                floors.append((floor*wa).sum(1));bad.append((floor*pa).sum(1))
                massbad.append(((ta<qc-.02)*pa*2).sum(1))
            groups[split]=dict(rows=len(ids),unavoidable_fit_rmse=float(torch.cat(floors).mean().sqrt()),
                unavoidable_posterior_rmse=float(torch.cat(bad).mean().sqrt()),
                acting_posterior_mass_below_call_by_02=float(torch.cat(massbad).mean()))
        result[name]=groups
    models={}
    for tag in ('prior','multirange','range_focus','independent','potential'):
        for path in sorted((OUT/tag).glob('*.pt')):
            net=load_context(path,d,t,c);summary={}
            for name,ds in data.items():
                summary[name]={split:ds.metrics(net,ids) for split,ids in [('train',ds.train),('heldout',ds.valid)]}
            models[tag+'/'+path.stem]=summary
            del net
    atomic(OUT/'data_feasibility.json',dict(data=result,models=models))
    event(stage='data_audit_complete',feasibility=result)


if __name__=='__main__':run()
