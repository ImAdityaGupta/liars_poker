"""Re-evaluate a saved float32 policy using float64 full-game backups."""
import argparse
import json
import torch
from scripts.pbs18_core import Tree
from scripts.pbs18_persistent import ExactCompletion, load_checkpoint


@torch.no_grad()
def main(a):
    torch.set_num_threads(4)
    e,_=load_checkpoint(a.checkpoint,'cuda');exact=ExactCompletion(e.d,e.truth)
    view=e
    if a.window_file:
        from scripts.run_pbs18_average_continuation import WindowView
        w=torch.load(a.window_file,map_location='cuda',weights_only=False)
        e.window_sums=w['sums'];e.window_choice=w['choice'];view=WindowView(e)
    p=exact.policy(view);f32=exact.tree.evaluate(p,*e.base)
    tree=Tree(e.d.double(),e.truth.double(),-1,0,shared_calls=True)
    f64=tree.evaluate(p.double(),*(x.double() for x in e.base))
    sums=p.new_zeros(1,exact.tree.n,len(e.d));sums.index_add_(1,exact.tree.parent,p)
    error=float((sums-1).abs().max())
    gap32=float(f32['gap_percent'][0]);gap64=float(f64['gap_percent'][0])
    assert abs(gap32-gap64)<1e-4,(gap32,gap64)
    assert error<1e-5,error
    row=dict(gap_float32_percent=gap32,gap_float64_percent=gap64,
             difference_pp=gap64-gap32,max_policy_row_sum_error=error,
             p1_win_percent=float(f64['p1_win'][0]),p2_win_percent=float(f64['p2_win'][0]))
    normalized=tree.evaluate(tree.normalize_strategy(p.double()),*(x.double() for x in e.base))
    row['gap_float64_renormalized_percent']=float(normalized['gap_percent'][0])
    row['renormalized_p1_win_percent']=float(normalized['p1_win'][0])
    row['renormalized_p2_win_percent']=float(normalized['p2_win'][0])
    print(json.dumps(row,indent=2));e.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--window-file');main(p.parse_args())
