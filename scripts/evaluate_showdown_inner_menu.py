"""Recompute exact fixed-menu attacks and check them on independent whole games."""
import argparse
import gc
import json
from pathlib import Path
import sys
import time
REPO=Path(__file__).resolve().parents[1];sys.path.insert(0,str(REPO))
import numpy as np
import torch
from scripts.showdown_four_meta_core import Game,load,Columns,D1Oracle,read_json,write_json
from scripts.showdown_inner_backward import EarlyAverage,best_response
from scripts.showdown_menu_replay import replay_menu
from scripts.run_showdown_fixed_target_backward import stats
from liars_poker.training.prefix_storage import load_prefix
from liars_poker.eval.gpu_sampled_best_response import counter_uniforms


@torch.inference_mode()
def main():
    import fcntl
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--iterations',type=int,default=30)
    p.add_argument('--variant',default='full');a=p.parse_args()
    root=a.root;out=root/'inner_backward_20261102'/a.variant;torch.set_num_threads(1)
    with (root/'rotation_owner.lock').open('a') as l1,(root/'owner.lock').open('a') as l2,(root.parent/'showdown_rank6_rotation_20261028/owner.lock').open('a') as l3:
        for l in (l1,l2,l3):fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        summary=read_json(out/'summary.json');paths=list(map(Path,summary['columns']))
        targets=[root/'solves/p1_04/policy_02000',out/f'policy_{a.iterations:05d}']
        g=Game(load(root/'baseline'));store=Columns(g,paths)
        avg=EarlyAverage(g,len(paths),1);results=[];predictions=[]
        for target in targets:
            state=load_prefix(target,device=g.device)
            for d in (0,2):avg.tables[d].copy_(state['average'][d])
            del state
            br=best_response(avg,lambda lo,hi,m:torch.as_tensor(store.arrays[m][lo:hi],device=g.device),1,batch=2048)
            predictions.append((1-br['utility'])/2);results.append(br)
        assert abs(predictions[1]-summary['rows'][-1]['p1_lower'])<1e-7,'Exported target disagrees with measured inner-game bound'
        del avg;store.close();del store;gc.collect();torch.cuda.empty_cache()
        games=[Game(load(t)) for t in targets]
        assert [p.name for p in paths[:2]]==['selfplay','call_p1']
        # Column manifests, not naming assumptions, define the frozen oracle.
        options=[g,None]+[D1Oracle(load(Path(read_json(path/'manifest.json')['target_policy'])),1,
                                   public_batch=4096,child_batch=8192) for path in paths[2:]]
        seed=2026110217;values=[];start=time.perf_counter()
        for lo in range(0,1048576,8192):
            draws=counter_uniforms(seed,lo,8192,g.k+2,1)
            block=np.column_stack([replay_menu(game,result,options,draws) for game,result in zip(games,results)])
            assert np.isfinite(block).all()
            values.append(block)
            if lo%65536==0:write_json(out/'menu_replay_progress.json',dict(done=lo+8192,total=1048576,seconds=time.perf_counter()-start))
        v=np.concatenate(values);np.savez_compressed(out/'menu_replay_scores.npz',scores=v)
        result=dict(seed=seed,predictions=predictions,targets=list(map(str,targets)),scores=[stats(v[:,i]) for i in (0,1)],
                    paired_improvement=stats(v[:,1]-v[:,0]),seconds=time.perf_counter()-start,
                    definition='P1 wins vs its own exact early/menu BR in existing estimated tables, followed by frozen selected suffix; independent whole games')
        write_json(out/'menu_replay.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
