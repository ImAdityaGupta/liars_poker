"""Fixed-tree controls for the finite persistent-growth testbed."""
import argparse
import json
from pathlib import Path
import time
import torch
from scripts.pbs18_persistent import ExactCompletion, engine, grow, load_checkpoint, save_checkpoint
from scripts.pbs_gsg_search import GSGTree
from scripts.run_pbs18_persistent import atomic, sync


@torch.no_grad()
def main(a):
    torch.set_num_threads(4);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if (out/'results.json').exists():raise RuntimeError('Choose a fresh output directory')
    result=json.loads(Path(a.extension_results).read_text())
    final=[r for r in result['rows'] if r['arm']=='reset_average'][-1]
    e,ext=load_checkpoint(a.checkpoint,'cuda',graph=True);d,t=e.d,e.truth
    exact=ExactCompletion(d,t);rows=[]
    def score(arm,e,updates,seconds):
        row=dict(arm=arm,updates=updates,edges=e.tree.e,edge_updates=e.tree.e*updates,seconds=seconds,**exact.score(e))
        rows.append(row);atomic(out/'results.json',rows);print(json.dumps(row),flush=True)
        save_checkpoint(out/f'{arm}.pt',e,e.tree.extensions)
    # Keep all the regrets, start a fresh averaging window on the unchanged tree.
    e=grow(e,GSGTree(18,-1,0,d.device,2,ext),mode='reset_average',graph=True)
    done=0;seconds=0.
    for target in sorted(set([final['added_updates'],round(final['edge_updates']/e.tree.e)])):
        before=time.perf_counter();e.advance(target-done);sync(d);seconds+=time.perf_counter()-before;done=target
        score('unchanged_small_tree',e,target,seconds)
    e.close()
    saved,ext=load_checkpoint(a.expanded_checkpoint,'cuda');net=saved.choice_leaf_net;saved.close();del saved
    e=engine(d,t,net,ext,graph=True);target=round(final['edge_updates']/e.tree.e)
    before=time.perf_counter();e.advance(target);sync(d)
    score('fresh_expanded_tree',e,target,time.perf_counter()-before);e.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--expanded-checkpoint',required=True)
    p.add_argument('--extension-results',required=True);p.add_argument('--output',required=True);main(p.parse_args())
