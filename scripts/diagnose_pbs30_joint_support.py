"""Reproduce the sampler failure from the actual saved round-one network."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs30_runtime import game30,new_model,Search
from scripts.pbs18_core import Tree
from scripts.pbs18_block_learning import advance_block as old_advance
from scripts.pbs30_sampling import advance_block as new_advance


@torch.no_grad()
def main():
    torch.set_num_threads(1);torch.manual_seed(20261104+2018);torch.set_float32_matmul_precision('high')
    out=Path('artifacts/pbs30_20261104/main');d,t,c=game30('cuda');net=new_model(d,t,c)
    net.load_state_dict(torch.load(out/'round0001.pt',map_location='cuda',weights_only=False)['model']);net.chunk=65536
    search=Search(d,t,net,leaf_budget=262144);root=d.new_full((1,35),1/35)
    trace=search.solve(-1,0,root,root,512,values=False,trace=True)['trace'].cpu()
    dc,tc,cc=game30();tree=Tree(dc,tc,-1,0,depth=2);root=root.cpu();weights=torch.arange(1,513).float()
    for batch in range(64):
        draws=torch.multinomial(weights,512,replacement=True)
        child=old_advance(tree,trace[draws],root.expand(512,-1),root.expand(512,-1),.25)
        joint=(child['x'].double()*(child['y'].double()@dc.double().T)).sum(1)
        invalid=(joint==0).nonzero().flatten()
        if not len(invalid):continue
        i=int(invalid[0]);x=child['x'][i:i+1];y=child['y'][i:i+1];last=int(child['last'][i])
        local=Tree(dc,tc,last,int(child['actor'][i]),depth=2)
        try:old_advance(local,local.uniform,x,y,exploration=0)
        except RuntimeError as error:message=str(error)
        else:raise AssertionError('Expected legacy sampler to fail')
        fixed=new_advance(local,local.uniform,x,y,exploration=0)
        assert fixed['impossible_joint']==1 and len(fixed['last'])==0
        support0=(x[0]>0).nonzero().flatten();support1=(y[0]>0).nonzero().flatten()
        assert not bool(dc[support0[:,None],support1].any())
        result=dict(source='round0001.pt',sampled_openings=(batch+1)*512,last=last,
                    x_sum=float(x.sum()),y_sum=float(y.sum()),joint_mass=float(joint[i]),
                    p1_rank_counts=cc[support0].int().tolist(),p2_rank_counts=cc[support1].int().tolist(),
                    legacy_error=message,fixed_discards_impossible_branch=True)
        torch.save(dict(x=x,y=y,last=last),out/'joint_support_reproduction.pt')
        (out/'joint_support_reproduction.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
        return
    raise AssertionError('No incompatible example found in 32768 opening samples')


if __name__=='__main__':main()
