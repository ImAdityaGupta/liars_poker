"""Small CPU-only publication validation and conditional opening comparison."""
import argparse,json,time
from pathlib import Path
import torch
from scripts.pbs_six_frontier_study import OUT,SOURCE,atomic,save
from scripts.pbs_checkpoint_policy import CheckpointOpening

@torch.no_grad()
def main(source):
    torch.set_num_threads(2);began=time.perf_counter()
    old=CheckpointOpening.load(SOURCE,cached_chunks=4)
    new=CheckpointOpening.load(source,cached_chunks=4)
    env=torch.load(source/'environment.pt',map_location='cpu',weights_only=True)
    counts=env['hand_counts'];d=env['d'].double();weight=d.sum(1);weight/=weight.sum()
    rows=0;max_error=0.
    for history in [0]+[1<<k for k in range(new.k)]:
        p=new.rows(history)
        assert torch.isfinite(p).all() and (p>=0).all()
        err=float((p.sum(1)-1).abs().max());max_error=max(max_error,err)
        assert err<2e-6
        last=history.bit_length()-1
        if last<0:assert (p[:,0]==0).all()
        else:assert (p[:,1:last+2]==0).all()
        rows+=len(p)
    a,b=old.rows(0).double(),new.rows(0).double()
    def categories(p):
        return torch.stack((p[:,1:7].sum(1),p[:,7:13].sum(1),p[:,13:].sum(1)),1)
    ca,cb=categories(a),categories(b);conditions={'all':torch.ones(len(d),dtype=torch.bool)}
    for n in range(5):conditions[f'rank6_count_{n}']=counts[:,-1]==n
    for n in range(3):conditions[f'pair_ranks_{n}']=(counts>=2).sum(1)==n
    conditions['has_trips']=(counts>=3).any(1)
    summaries={}
    for name,mask in conditions.items():
        mass=float(weight[mask].sum())
        if not mass:continue
        summaries[name]=dict(deal_probability=mass,original_percent=(100*(ca[mask]*weight[mask,None]).sum(0)/mass).tolist(),
            refitted_percent=(100*(cb[mask]*weight[mask,None]).sum(0)/mass).tolist())
    delta=cb[:,0]-ca[:,0];ix=torch.argsort(delta.abs(),descending=True)[:20]
    changed=[dict(hand_counts=counts[i].tolist(),deal_probability=float(weight[i]),
        original_high_percent=float(100*ca[i,0]),refit_high_percent=float(100*cb[i,0]),
        high_change_pp=float(100*delta[i])) for i in ix]
    report=dict(update=new.metrics['updates'],average=new.metrics,validated_rows=rows,
        max_normalization_error=max_error,categories=['high','pair','other'],conditions=summaries,
        largest_hand_changes=changed,seconds=time.perf_counter()-began,
        note='CPU read of saved played average. Conditional behavior, not strength or optimality.')
    atomic(source.parent/f'publication_{new.metrics["updates"]}.json',report)
    save(source.parent/f'opening_{new.metrics["updates"]}.pt',dict(original=a.float(),refitted=b.float(),
        hand_counts=counts,deal_marginal=weight.float()))
    print(json.dumps({k:v for k,v in report.items() if k not in ('conditions','largest_hand_changes')},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);main(p.parse_args().source)
