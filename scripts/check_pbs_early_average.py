"""Online first-four averages equal full replay, including zero-CF skips."""
from pathlib import Path
import tempfile
import shutil
import torch
from scripts.pbs_six_common import OUT,atomic,event
from scripts.pbs_continuation_game_engine import ContinuationGameBank
from scripts.pbs_streaming_opening import StreamingOpening
from scripts.pbs_upper_trace import UpperTrace,prefix_indices
from scripts.pbs_trace_columns import TraceColumns
from scripts.pbs_partition_replay import PartitionReplay


@torch.no_grad()
def main(pinned=False,resident=False):
    torch.set_num_threads(2);torch.manual_seed(291129)
    k,h=10,7;d=torch.rand(h,h,device='cuda');d=(d+d.T)/2;d/=d.sum()
    truth=(torch.rand(h,h,k,device='cuda')>.5).float();truth=torch.maximum(truth,truth.transpose(0,1))
    net=ContinuationGameBank(d,truth,torch.rand(k,2,2,h,h,device='cuda')*2-1)
    x=torch.rand(1,h,device='cuda');y=torch.rand_like(x);x[:,0]=0;y[:,1]=0
    folder=Path(tempfile.mkdtemp(prefix='early_check_',dir=OUT));w=UpperTrace(folder,dict(test=True),create=True)
    stream=StreamingOpening(d,truth,net,x,y,target_nodes=100,max_batch=3,precision='fixed12',
        algorithm='ANS',early_average=True,trace_writer=w,pinned_averages=pinned,resident_averages=resident)
    stream.advance(8)
    # Force zero opponent CF reach at every two-claim prefix for one update.
    seat_edges=stream.top.tree.seat_edges[1];call=stream.top.tree.column[seat_edges]==0
    stream.top.p[1].zero_();stream.top.p[1][:,call]=1.
    stream.advance(9)
    columns=TraceColumns(w,prefix_indices(stream.top,stream.plans)).build();worst=0.
    for pi,plan in enumerate(stream.plans):
        r=PartitionReplay(d,truth,net,plan,pi,columns.read(pi),[x,y],precision='fixed12',
            counters=w.counters(),averages=True).advance()
        for seat in (0,1):
            actual=stream.early.rows[pi][seat].cpu();expected=r.parent.sums[seat][:,:actual.shape[1]].cpu()
            worst=max(worst,float((actual-expected).abs().max()))
            torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-5)
        del r
    atomic(OUT/('resident_average_parity.json' if resident else 'pinned_average_parity.json' if pinned else 'early_average_parity.json'),dict(passed=True,updates=w.count,max_sum_error=worst))
    event(stage='early_average_passed',updates=w.count,max_sum_error=worst);shutil.rmtree(folder)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--pinned',action='store_true');p.add_argument('--resident',action='store_true')
    a=p.parse_args();main(a.pinned,a.resident)
