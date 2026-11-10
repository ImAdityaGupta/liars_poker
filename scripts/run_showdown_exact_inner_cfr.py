"""Full-tree deterministic CFR+ with exact fixed-menu gap checks."""
import argparse
import gc
import json
from pathlib import Path
import sys
import time
REPO=Path(__file__).resolve().parents[1];sys.path.insert(0,str(REPO))
import torch
from scripts.showdown_four_meta_core import Game,load,Columns,read_json,write_json
from scripts.showdown_inner_backward import EarlyAverage,best_response
from scripts.run_showdown_inner_backward import export


def restore_regrets(current,state):
    for dst,src in zip(current.tables,state['regret']):
        assert dst.shape==src.shape
        dst.copy_(src)
    current.menu.copy_(state['menu'].reshape_as(current.menu))


@torch.inference_mode()
def main():
    import fcntl
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--updates',type=int,default=100);p.add_argument('--batch',type=int,default=2048)
    p.add_argument('--warm',action='store_true');a=p.parse_args()
    root=a.root;out=root/'inner_backward_20261102'/('warm_cfr' if a.warm else 'exact_cfr');out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    with (root/'rotation_owner.lock').open('a') as l1,(root/'owner.lock').open('a') as l2,(root.parent/'showdown_rank6_rotation_20261028/owner.lock').open('a') as l3:
        for l in (l1,l2,l3):fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        def log(**row):
            row['time']=time.time();write_json(out/'progress.json',row)
            with (out/'trace.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(json.dumps(row),flush=True)
        log(stage='loading');g=Game(load(root/'baseline'));source=read_json(root/'solves/p1_04/complete.json')
        paths=list(map(Path,source['columns']));store=Columns(g,paths)
        current=EarlyAverage(g,len(paths),1);average=EarlyAverage(g,len(paths),1)
        if a.warm:
            from scripts.showdown_meta_checkpoint import load_checkpoint
            state=load_checkpoint(root/'solves/p1_04/checkpoint.pt.zst')
            assert state['iteration']==2000
            restore_regrets(current,state);del state;gc.collect()
            log(stage='warm_loaded',source_iteration=2000,regret_scale=1.,averaging='new linear average; old checkpoint untouched')
        def leaves(lo,hi,m):return torch.as_tensor(store.arrays[m][lo:hi],device=g.device)
        rows=[];started=time.perf_counter()
        for i in range(1,a.updates+1):
            begin=time.perf_counter()
            for seat in (0,1):
                current.accumulate(average,seat,i,batch=a.batch)
                best_response(current,leaves,seat,batch=a.batch,cfr=True)
            torch.cuda.synchronize();log(stage='update',iteration=i,seconds=time.perf_counter()-begin)
            if i in (1,5,10,20,50,a.updates):
                br=[best_response(average,leaves,s,batch=a.batch) for s in (0,1)]
                row=dict(iteration=i,p1_lower=(1-br[1]['utility'])/2,p1_upper=(1+br[0]['utility'])/2,
                         gap=(br[0]['utility']+br[1]['utility'])/2,elapsed_s=time.perf_counter()-started)
                assert row['gap']>=-1e-6;rows.append(row);log(stage='gap_check',**row)
                del br
                if i in (20,50,a.updates):export(average,root/'baseline',out/f'policy_{i:05d}',0)
        write_json(out/'summary.json',dict(rows=rows,columns=list(map(str,paths)),algorithm='Alternating full-tree CFR+, linear realization-weighted average',warm=a.warm,seconds=time.perf_counter()-started))
        del current,average;store.close();del store;gc.collect();torch.cuda.empty_cache()
        from scripts.run_showdown_four_meta import evaluate
        evaluate(out,'final_own_d1',out/f'policy_{a.updates:05d}',0,dict(eval_games=1048576,seed=20261102),float('inf'))
        log(stage='complete')
if __name__=='__main__':main()
