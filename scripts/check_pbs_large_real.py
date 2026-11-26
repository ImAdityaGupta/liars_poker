"""Full 246-hand sparse-range numerical comparison at later roots."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,json,time
import torch
from scripts.run_pbs_five_search import setup,clean
from scripts.pbs_sog_committed import MemoryChoiceEngine
from scripts.pbs_large_choice import LargeChoiceEngine
from scripts.pbs_gsg_search import GSGTree
from scripts.control_pbs_leaf_study import atomic,utc
from scripts.benchmark_pbs_large_choice import OUT

@torch.no_grad()
def main(args):
    torch.set_num_threads(4);torch.manual_seed(812)
    d,t,c,net=setup();reports=[]
    for actor,protected in [(0,None),(0,0),(1,1),(0,1),(1,0)]:
        x=torch.rand((2,len(d)),device='cuda');y=torch.rand_like(x)
        x[x<.3]=0;y[y<.3]=0;x/=x.sum(-1,keepdim=True);y/=y.sum(-1,keepdim=True)
        tree=GSGTree(t.shape[-1],48,actor,'cuda',2,[3])
        outputs=[]
        for cls in (MemoryChoiceEngine,LargeChoiceEngine):
            e=cls(tree,d,t,2,net=net,graph=True,protected=protected)
            if cls is LargeChoiceEngine:e.hand_tile=args.hand_tile
            e.compile(x,y,x.new_full(x.shape,.2) if protected is not None else None)
            e.advance(256);e.close()
            p,reach,values,br=e.inspect()
            joint=((x@d)*y).sum(-1)
            outputs.append(dict(average=[z.cpu() for z in p],
                own=[r[:,tree.parents[s]].cpu() for s,r in enumerate(reach)],
                value=[((v[:,0]*(x if s==0 else y)).sum(-1)/joint).cpu() for s,v in enumerate(values)],
                br=[((v[:,0]*(x if s==0 else y)).sum(-1)/joint).cpu() for s,v in enumerate(br)]))
            del p,reach,values,br,e;clean()
        row=dict(actor=actor,protected=protected)
        for name in ('average','value','br'):
            row[name+'_max_abs']=max(float((a-b).abs().max()) for a,b in zip(outputs[0][name],outputs[1][name]))
            if name=='average':
                differences=[]
                for s,(a,b) in enumerate(zip(outputs[0][name],outputs[1][name])):
                    diff=(a-b).abs();top=torch.topk(diff.flatten(),min(5,diff.numel())).indices
                    coordinates=torch.unravel_index(top,diff.shape)
                    differences.append(dict(seat=s,indices=torch.stack(coordinates,-1).tolist(),
                        difference=diff.flatten()[top].tolist(),own_reach=outputs[0]['own'][s].flatten()[top].tolist()))
                row['largest_policy_differences']=differences
                row['reach_weighted_policy_difference']=max(float(((a-b).abs()*r).sum()/r.sum())
                    for a,b,r in zip(outputs[0]['average'],outputs[1]['average'],outputs[0]['own']))
                root_degree=int(tree.degrees[0])
                root_diff=(outputs[0]['average'][actor][:,:root_degree]-outputs[1]['average'][actor][:,:root_degree]).abs().max()
                row['root_policy_max_abs']=float(root_diff)
                assert root_diff<1e-3
                assert row['reach_weighted_policy_difference']<1e-4
            else:
                for a,b in zip(outputs[0][name],outputs[1][name]):
                    torch.testing.assert_close(a,b,rtol=1e-4,atol=2e-5)
        reports.append(row);print(json.dumps(row),flush=True)
    suffix='' if args.hand_tile==32 else f'_tile{args.hand_tile}'
    atomic(OUT/('real_hand_parity'+suffix+'.json'),dict(utc=utc(),passed=True,updates=256,rows=reports))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hand-tile',type=int,default=32);main(p.parse_args())
