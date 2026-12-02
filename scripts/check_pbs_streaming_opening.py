"""End-to-end streamed uniform-six solve versus the resident reference."""
import argparse
import torch
from scripts.pbs_six_common import OUT,atomic,event
from scripts.pbs_streaming_opening import StreamingOpening
from scripts.pbs_large_tree import LargeTree
from scripts.pbs_continuation_game_engine import ContinuationGameBank,ContinuationGameEngine


@torch.no_grad()
def main(a):
    assert torch.cuda.is_available();torch.set_num_threads(1);torch.manual_seed(291129)
    torch.set_float32_matmul_precision('highest')
    k,h=9,7;d=torch.rand(h,h,device='cuda');d=(d+d.T)/2;d/=d.sum()
    t=(torch.rand(h,h,k,device='cuda')>.5).float();t=torch.maximum(t,t.transpose(0,1))
    net=ContinuationGameBank(d,t,torch.rand(k,2,2,h,h,device='cuda')*2-1)
    x=torch.rand(1,h,device='cuda')*.2;y=torch.rand_like(x)*.3;x[0,0]=0;y[0,1]=0
    full=ContinuationGameEngine(LargeTree(k,-1,0,'cuda',6,[]),d,t,net=net,graph=False);full.compile(x,y)
    stream=StreamingOpening(d,t,net,x,y,target_nodes=100,max_batch=3,progress=event)
    edges=[{(full.tree.masks[int(full.tree.parent[e])],int(full.tree.column[e])):i
            for i,e in enumerate(full.tree.seat_edges[s].cpu().tolist())} for s in (0,1)]
    leaves={full.tree.masks[n]:i for i,n in enumerate(full.tree.boundary.cpu().tolist())}
    rows=[]
    for stop in a.updates:
        full.advance(stop-int(full.counter));stream.advance(stop-stream.iteration)
        errors={}
        for seat in (0,1):
            top=stream.top
            ids=[edges[seat][(top.tree.masks[int(top.tree.parent[edge])],int(top.tree.column[edge]))]
                 for edge in top.tree.seat_edges[seat].cpu().tolist()]
            torch.testing.assert_close(top.reg[seat],full.reg[seat][:,ids],atol=2e-6,rtol=2e-4)
            expected=top.normalize(full.sums[seat][:,ids],seat)
            got=top.average()[seat]
            errors[f'top_average{seat}']=float((expected-got).abs().max())
            torch.testing.assert_close(expected,got,atol=2e-4,rtol=2e-4)
        for index,plan in enumerate(stream.plans):
            e=stream.load_part(index)
            for batch,history in enumerate(plan['histories']):
                masks=[history|(m<<(e.tree.last+1)) for m in e.tree.masks]
                for seat in (0,1):
                    # Metadata in the shared arena belongs to this active shape.
                    ids=[edges[seat][(masks[int(e.tree.parent[edge])],int(e.tree.column[edge]))]
                         for edge in e.tree.seat_edges[seat].cpu().tolist()]
                    z=full.reg[seat][:,ids];got=e.reg[seat][batch:batch+1]
                    error=float((z-got).abs().max()) if z.numel() else 0.
                    errors[f'reg{seat}']=max(errors.get(f'reg{seat}',0.),error)
                    torch.testing.assert_close(z,got,atol=2e-6,rtol=2e-4)
                ids=[leaves[masks[n]] for n in e.tree.boundary.cpu().tolist()]
                if not ids:continue
                for name in ('choice_reg','response_reg'):
                    z=getattr(full,name)[ids];got=getattr(e,name).view(e.batch,len(ids),-1,h)[batch]
                    error=float((z-got).abs().max()) if z.numel() else 0.
                    errors[name]=max(errors.get(name,0.),error)
                    torch.testing.assert_close(z,got,atol=2e-6,rtol=2e-4)
        row=dict(updates=stop,max_errors=errors,state_bytes=stream.store.bytes)
        rows.append(row);atomic(OUT/'streaming_parity.json',dict(passed=True,rows=rows));event(stage='streaming_parity',**row)
    event(stage='streaming_parity_passed')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--updates',type=int,nargs='+',default=[1,8,32]);main(p.parse_args())
