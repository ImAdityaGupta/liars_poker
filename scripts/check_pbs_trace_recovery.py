"""Crash-tail handling, trunk restore and exact suffix replay from disk."""
import argparse
from pathlib import Path
import shutil
import tempfile
import torch
from scripts.pbs_six_common import OUT,atomic,event
from scripts.pbs_upper_trace import UpperTrace,prefix_indices
from scripts.pbs_streaming_opening import StreamingOpening
from scripts.pbs_suffix_replay import SuffixReplay
from scripts.pbs_continuation_game_engine import ContinuationGameBank


@torch.no_grad()
def main(a):
    assert torch.cuda.is_available();torch.set_num_threads(1);torch.manual_seed(291129)
    torch.set_float32_matmul_precision('highest')
    h,k=5,8;d=torch.rand(h,h,device='cuda');d=(d+d.T)/2;d/=d.sum()
    t=(torch.rand(h,h,k,device='cuda')>.5).float();net=ContinuationGameBank(d,t,torch.rand(k,2,2,h,h,device='cuda')*2-1)
    x=torch.rand(1,h,device='cuda')*.1;y=torch.rand_like(x)*.2
    results=[];OUT.mkdir(exist_ok=True,parents=True)
    for precision in ('f32','stochastic'):
        folder=Path(tempfile.mkdtemp(prefix='trace_smoke_',dir=OUT))
        identity=dict(test='trace_recovery_v1',precision=precision)
        writer=UpperTrace(folder,identity,create=True)
        stream=StreamingOpening(d,t,net,x,y,target_nodes=100,max_batch=3,precision=precision,trace_writer=writer)
        stream.advance(a.updates)
        expected_top=[[z.cpu().clone() for z in values] for values in (stream.top.reg,stream.top.sums,stream.top.p)]
        # A process died after writing an incomplete next record. Only committed
        # records are read, and the next append replaces the uncommitted tail.
        with writer.path.open('ab') as f:f.write(b'INCOMPLETE NEXT RECORD')
        restored=UpperTrace(folder,identity);restored.restore_top(stream.top)
        for expected,got in zip(expected_top,(stream.top.reg,stream.top.sums,stream.top.p)):
            for aa,bb in zip(expected,got):assert torch.equal(aa,bb.cpu())
        dense=restored.dense();indices=prefix_indices(stream.top,stream.plans)
        maximum=0.
        for index,(plan,(first,response)) in enumerate(zip(stream.plans,indices)):
            old,new,other=[torch.from_numpy(z.copy()) for z in (dense[0][:,first],dense[2][:,first],dense[1][:,response])]
            replay=SuffixReplay(d,t,net,plan['second'],old,new,other,[x,y],precision=precision,averages=True).replay()
            current=stream.load_part(index)
            for name in ('reg0','reg1','choice','response'):
                aa=(replay.reg[int(name[-1])] if name.startswith('reg') else
                    replay.choice_reg if name=='choice' else replay.response_reg)
                bb=(current.reg[int(name[-1])] if name.startswith('reg') else
                    current.choice_reg if name=='choice' else current.response_reg)
                error=float((aa-bb).abs().max()) if aa.numel() else 0.
                maximum=max(maximum,error)
                torch.testing.assert_close(aa,bb,atol=2e-7,rtol=2e-4)
            replay.close();del replay
        row=dict(precision=precision,updates=a.updates,max_state_error=maximum,trace_bytes=writer.manifest['committed_bytes'])
        results.append(row);event(stage='trace_recovery_passed',**row)
        # These are newly created temporary test artifacts, not saved policies.
        shutil.rmtree(folder)
    atomic(OUT/'trace_recovery.json',dict(passed=True,rows=results))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--updates',type=int,default=8);main(p.parse_args())
