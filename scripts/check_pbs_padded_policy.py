"""Check played averages and conditional values, not only tiny CF regrets."""
import gc
import torch
from scripts.pbs_six_common import OUT,atomic,event
from scripts.pbs_trace_policy import TraceOpening
from scripts.pbs_upper_trace import UpperTrace,prefix_indices
from scripts.pbs_trace_columns import TraceColumns
from scripts.pbs_partition_reference import HalfPassEngine
from scripts.pbs_large_tree import LargeTree
from scripts.pbs_partition_replay import PartitionReplay
from scripts.pbs_continuation_game_engine import ContinuationGameBank


@torch.no_grad()
def main():
    torch.set_num_threads(8);torch.use_deterministic_algorithms(True)
    pub=TraceOpening(OUT/'full69_growth_stress_v1/policy_16')
    env=torch.load(pub.folder/'environment.pt',map_location='cuda',weights_only=True)
    d,t=env['d'],env['truth'];net=ContinuationGameBank(d,t,env['experts'])
    x=d.new_full((1,len(d)),1/len(d));plans=pub.manifest['plans']
    top=HalfPassEngine(LargeTree(69,-1,0,d.device,2,[]),d,t,net=net,graph=False);top.compile(x,x)
    writer=UpperTrace(pub.folder,pub.manifest['identity'])
    cols=TraceColumns(writer,prefix_indices(top,plans)).build();rows=[]
    for pi in (35,95):
        traces=cols.read(pi);start=pub.manifest['average_start'];counters=writer.counters()
        weights=torch.tensor([counters[i]+1 if i>=start else 0 for i in range(writer.count)],device=d.device)
        incoming=[traces[2].to(d.device)*x,traces[1].to(d.device)*x]
        mass=[((incoming[0]@d.T)*weights[:,None,None]).sum(0),((incoming[1]@d)*weights[:,None,None]).sum(0)]
        saved=None
        for pad in (False,True):
            r=PartitionReplay(d,t,net,plans[pi],pi,traces,[x,x],precision='fixed12',
                growth=writer.manifest['growth'],counters=counters,average_start=start,averages=True)
            r.overlay.pad_children=pad;r.advance()
            degree=69-plans[pi]['second'];sums=r.parent.sums[0][:,:degree]
            den=sums.sum(1,keepdim=True);p=torch.where(den>0,sums/den.clamp_min(1e-30),torch.full_like(sums,1/degree)).cpu()
            values=[torch.where(m>0,v/m.clamp_min(1e-30),0).cpu() for v,m in zip(r.parent.value_sum,mass)]
            if saved is None:saved=(p,values)
            else:
                tv=(p-saved[0]).abs().sum(1)/2
                error=max(float((u-v).abs().max()) for u,v in zip(values,saved[1]))
                assert float(tv.max())<.002,(pi,float(tv.max()))
                assert error<.0005,(pi,error)
                row=dict(partition=pi,max_root_average_tv=float(tv.max()),mean_root_average_tv=float(tv.mean()),max_conditional_value_error=error)
                rows.append(row);event(stage='padded_played_policy_passed',**row)
            del r;gc.collect();torch.cuda.empty_cache()
    atomic(OUT/'padded_played_policy.json',dict(passed=True,rows=rows))


if __name__=='__main__':main()
