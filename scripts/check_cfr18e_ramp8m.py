"""Exercise 18e tabular updates, resume, O4 CUDA fitting and bounded CPU tuning."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('MKL_NUM_THREADS','1')
import argparse,json,sys,time,gc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.run_cfr_plus_18_root_o4_followup import make_trainer,roots_for
from liars_poker.algo.cfr_discount_tabular import TabularDiscountTrainer
from liars_poker.training.average_policy_refit import freeze_input,fit_one,publish_online
from liars_poker.serialization import load_policy
from liars_poker import EXACT,InfoSet

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--device',default='cpu');ap.add_argument('--tune',action='store_true');a=ap.parse_args()
    a.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    t=make_trainer('ramp8m',allow_exact=True,regret_capacity=200000,strategy_capacity=200000)
    assert t.encoder.action_dim==20 and t.regret_table.shape==(2621440,20)
    assert not t.use_regret_network and t.regret_train_steps==0 and not t.call_averaging
    assert roots_for('ramp8m',0,72000)==512 and roots_for('ramp8m',36000,72000)==32768
    assert roots_for('ramp8m',72000,72000)==65536
    t.run_iteration(traversals_per_player=64)
    assert torch.isfinite(t.regret_table).all()
    assert t.regret_table[:,19].count_nonzero()>0,'EXACT never learned a nonzero regret'
    ckpt=a.output/'smoke_checkpoint.pt';torch.save(t.checkpoint_dict(),ckpt)
    t2=TabularDiscountTrainer.load_fork_checkpoint(ckpt)
    assert t2.spec.allow_exact and t2.encoder.action_dim==20
    keys=t.table_initialized.nonzero().flatten()
    torch.testing.assert_close(t2.regret_table[keys],t.regret_table[keys],rtol=0,atol=0)
    t2.run_iteration(traversals_per_player=64)
    assert t2.iteration==2
    directory=a.output/'0001m';directory.mkdir(exist_ok=True)
    progress=dict(measured_training_s=60.)
    publish_online(t2,directory,progress)
    freeze_input(t2,directory/'FIT_INPUT.pt',progress)
    fit_one(directory/'FIT_INPUT.pt',steps=20,batch_size=1024,threads=1,device=a.device)
    p,spec=load_policy(str(directory/'average_policy'))
    assert spec.allow_exact and p.encoder.action_dim==20
    distribution=p.action_probs(InfoSet(pid=1,hand=(1,1),history=(0,)))
    assert EXACT in distribution and abs(sum(distribution.values())-1)<1e-5
    result=dict(exact_action_trained=True,checkpoint_resume=True,o4_device=a.device,
                serialized_exact_policy=True,table_shape=list(t.regret_table.shape),timings=[])
    del t,t2;gc.collect()
    if a.tune:
        for threads,batch in [(1,512),(2,512),(4,512),(8,512),(12,512),(4,2048),(4,8192)]:
            torch.set_num_threads(threads)
            tr=make_trainer('ramp8m',allow_exact=True,traversal_batch_size=batch,
                            regret_capacity=400000,strategy_capacity=200000)
            durations=[]
            for _ in range(3):
                before=time.perf_counter();tr.run_iteration(traversals_per_player=1024)
                durations.append(time.perf_counter()-before)
            row=dict(threads=threads,batch=batch,seconds=durations,median=float(np.median(durations[1:])))
            result['timings'].append(row);print(json.dumps(row),flush=True)
            del tr;gc.collect()
    (a.output/'checks.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
