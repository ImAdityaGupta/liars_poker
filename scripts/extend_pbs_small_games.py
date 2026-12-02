"""Compute-scaling check on saved data; preserve every earlier selected model."""
import argparse
import os
import subprocess
import sys
import time
import traceback
import torch
from scripts.run_pbs_context_research import ROOT,OUT,setup,read,atomic,event,clean
from scripts.control_pbs_leaf_study import identity,same
from scripts.probe_pbs_data_density import RangeData,FOLDER
from scripts.pbs_small_continuation_game import SmallContinuationGame


def run(configurations=((2,2),(4,4)),output_name='small_game_extended.json'):
    folder=FOLDER/'extended';folder.mkdir(exist_ok=True)
    d,t,c,original=setup();rows=[]
    for path in sorted(FOLDER.glob('rows_*.pt'),key=lambda p:int(p.stem.split('_')[1])):
        rows+=torch.load(path,map_location='cpu',weights_only=False)
    ds=RangeData(d,rows);fresh=RangeData(d,torch.load(FOLDER/'transfer_rows.pt',map_location='cpu',weights_only=False),split_at=0)
    claim=int(ds.last[0]);base=(original.call_utility+original.correction).clamp(-1,1).detach();results={}
    for a,b in configurations:
        name=f'actor{a}_opponent{b}';torch.manual_seed(261126);gen=torch.Generator(device=d.device).manual_seed(26112691)
        net=SmallContinuationGame(d,t,base[claim],claim,a,b,updates=64)
        opt=torch.optim.Adam(net.parameters(),lr=.0003);curve=[];best=None;start=time.perf_counter()
        # Reproduce the inexpensive first 8k exactly so Adam and sampling state
        # remain continuous. The prior 8k files are never overwritten.
        for step in range(32001):
            if step in (0,8000,16000,24000,32000):
                with torch.no_grad():
                    metrics={k:group.metrics(net,ix) for k,group,ix in [('train',ds,ds.train),('valid',ds,ds.valid),('fresh_real',fresh,fresh.valid)]}
                row=dict(step=step,metrics=metrics,seconds=time.perf_counter()-start);curve.append(row)
                if best is None or metrics['valid']['weighted_rmse']<best['metrics']['valid']['weighted_rmse']:
                    best=row;torch.save(dict(a=a,b=b,claim=claim,experts=net.experts.detach().cpu(),step=step),folder/f'{name}.pt')
                results[name]=dict(best=best,curves=curve,selection='128 same-family validation PBSs only; fresh-real set is diagnostic, not checkpoint selection.')
                atomic(OUT/output_name,results)
                event(stage='small_game_extended',arm=name,step=step,target=32000,
                    valid_rmse=metrics['valid']['weighted_rmse'],fresh_real_rmse=metrics['fresh_real']['weighted_rmse'])
            if step==32000:break
            ix=ds.train[torch.randint(len(ds.train),(64,),generator=gen,device=d.device)]
            pred=net.predict(ds.last[ix],ds.x[ix],ds.y[ix],ds.actor[ix])
            loss=((pred-ds.target[ix]).square()*ds.weights[ix]).sum(1).mean()+.001*(net.experts-base[claim]).square().mean()
            assert bool(torch.isfinite(loss))
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
            with torch.no_grad():net.experts.clamp_(-1,1)
        torch.save(dict(a=a,b=b,claim=claim,experts=net.experts.detach().cpu(),optimizer=opt.state_dict(),generator=gen.get_state(),step=32000),folder/f'{name}_resumable.pt')
        saved=torch.load(folder/f'{name}.pt',map_location=d.device,weights_only=False);net.experts.data.copy_(saved['experts']);net.clear();net.updates=256
        with torch.no_grad():
            metrics={k:group.metrics(net,ix) for k,group,ix in [('valid',ds,ds.valid),('fresh_real',fresh,fresh.valid)]}
        results[name]['selected_256_updates']=metrics;atomic(OUT/output_name,results)
        net.clear();del net,opt;clean()
    atomic(OUT/'queue.json',dict(stage='complete',note='Finite concentrated-data and compute-scaling tests complete. No whole-game policy promoted.'))
    event(stage='small_game_extended_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--actor-only',action='store_true');a=p.parse_args()
    tag='small_game_actor_only' if a.actor_only else 'small_game_extended'
    if a.launch:
        if not a.actor_only:assert read(OUT/'queue.json').get('stage')=='complete'
        old=read(OUT/f'{tag}_launch.json');assert not(old and same(old))
        with (OUT/f'{tag}.log').open('a') as f:
            q=subprocess.Popen([sys.executable,'-u','-m','scripts.extend_pbs_small_games']+(['--actor-only'] if a.actor_only else []),cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,
                start_new_session=True,env=dict(os.environ,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))
        atomic(OUT/f'{tag}_launch.json',identity(q.pid));print(q.pid)
    else:
        try:
            if a.actor_only:
                while same(read(OUT/'small_game_extended_launch.json')):time.sleep(5)
                assert read(OUT/'queue.json').get('stage')=='complete'
            atomic(OUT/'queue.json',dict(stage=tag,note='Matched 32k fitting on saved labels. Fresh-real validation is diagnostic only. Actor-only control matches the four matrices of the two-by-two game.'))
            run(((4,1),),tag+'.json') if a.actor_only else run()
        except BaseException:
            event(stage='failed',error=traceback.format_exc());atomic(OUT/'queue.json',dict(stage='failed',error=traceback.format_exc()));raise
