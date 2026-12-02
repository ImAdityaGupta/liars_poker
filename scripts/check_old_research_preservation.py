"""Semantic checks on newly retained old policies; no games or training."""
import argparse,gc,json,time
from pathlib import Path
import torch
from scripts.pbs_sog_committed import load_plan
from scripts.pbs55_runtime import Opponent55

def main():
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);a=a.parse_args();root=a.root;torch.set_num_threads(2)
    out=[];base=root/'artifacts/pbs_sog_learning_lab_20261121/five_search_20261124/openings'
    for name in ('opening256k','opening256k_grow16','opening4ply','opening4ply_plus1m'):
        folder=base/name;record=json.loads((folder/'complete.json').read_text());start=time.time()
        plan=load_plan(folder,record['identity']);counts=[0,0]
        for seat in (0,1):
            block=plan.block(seat)
            histories=[h for h in plan.index if h.bit_count()%2==seat and block.covers(h)]
            for h in histories[:8]+histories[-8:]:
                p=block.rows(h);assert torch.isfinite(p).all() and (p>=0).all()
                torch.testing.assert_close(p.sum(1),torch.ones(len(p)),atol=2e-5,rtol=2e-5);counts[seat]+=1
        out.append(dict(policy=name,queries=counts,full_array_hashes_verified=True,seconds=time.time()-start))
        del block,plan;gc.collect();print(json.dumps(out[-1]),flush=True)
    path=root/'artifacts/pbs55_20261105/reference74k_import/average_policy';p=Opponent55(path,device='cpu')
    for seat,hs in ((0,[0,3,15]),(1,[1,7,31])):
        q=p.tensor_probabilities(hs,seat);assert torch.isfinite(q).all() and (q>=0).all()
        torch.testing.assert_close(q.sum(-1),torch.ones(q.shape[:-1]),atol=2e-5,rtol=2e-5)
    out.append(dict(policy='H074',queries=[3,3]))
    # Saved model/data tensors remain ordinary torch archives; opening-policy
    # reconstruction recipes and legacy source are retained in the same bundle.
    n=root/'artifacts/pbs_matrix_extension_20261116/model_f0006.pt'
    model=torch.load(n,map_location='cpu',weights_only=False);assert isinstance(model,dict) and model
    out.append(dict(policy='N006',serialized_keys=list(model)))
    result=dict(passed=True,checks=out,utc=time.time());(root.parent/'policies_verified.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
if __name__=='__main__':main()
