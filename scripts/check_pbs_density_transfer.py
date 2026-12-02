"""Fresh real PBSs outside the training range bank; fixed teacher-tree test."""
import argparse
import os
import subprocess
import sys
import time
import traceback
import numpy as np
import torch
from scripts.run_pbs_context_research import ROOT,OUT,setup,read,atomic,event,clean
from scripts.control_pbs_leaf_study import identity,same
from scripts.probe_pbs_data_density import RangeData,FOLDER
from scripts.pbs_large_search import LargeChoiceSearch
from scripts.pbs_large_choice import LargeChoiceEngine
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
from scripts.pbs_context_m import ContextM
from scripts.probe_pbs_noncollapsed_routing import RoutedContext
from scripts.pbs_bayesian_leaf import BayesianLeaf
from scripts.pbs_small_continuation_game import SmallContinuationGame


def load_model(name,d,t,base,original):
    if name=='original':return original
    s=torch.load(FOLDER/f'{name}.pt',map_location=d.device,weights_only=False);claim=s['claim']
    if 'a' in s:
        net=SmallContinuationGame(d,t,base[claim],claim,s['a'],s['b'],updates=256)
        net.experts.data.copy_(s['experts']);return net
    if s['kind']=='dense':net=ChoiceMatrixValue(d,t);net.correction.data.copy_(original.correction)
    elif s['kind']=='game':net=BayesianLeaf(d,t,base,updates=256)
    elif name.startswith('routed'):
        stats={k.removeprefix('routing_'):v for k,v in s['state'].items() if k.startswith('routing_')}
        net=RoutedContext(d,t,base,stats,name=='routed_residual').to(d.device)
    else:net=ContextM(d,t,base,'global4').to(d.device)
    with torch.no_grad():
        for key,value in s['state'].items():
            target=net.state_dict()[key]
            if key in ('correction','experts','claim.weight','hand_weights','hand_bias'):target[claim:claim+1].copy_(value)
            else:target.copy_(value)
    return net


@torch.no_grad()
def run():
    d,t,c,original=setup();recipe=read(FOLDER/'recipe.json');claim=recipe['last'];actor=recipe['actor']
    source=torch.load(OUT.parent/'matrix_refit_20261125/teacher_rows.pt',map_location='cpu',weights_only=False)
    bank=torch.load(OUT/'broader_data/rows.pt',map_location='cpu',weights_only=False)
    excluded={r['history'] for r in bank if r['last']==claim and r['actor']==actor}
    pool=list({r['history']:r for r in source if r['history'] not in excluded and r['last']==claim and r['history'].bit_count()%2==actor}.values())
    rng=np.random.default_rng(26112695);chosen=[pool[int(i)] for i in rng.choice(len(pool),min(32,len(pool)),replace=False)]
    assert chosen,'No genuinely fresh anchor histories at the selected claim'
    atomic(FOLDER/'transfer_recipe.json',dict(histories=[str(r['history']) for r in chosen],pool=len(pool),seed=26112695,
        note='New real ranges from distinct anchor histories; neither targets nor their inputs were in the density training bank. Reuses fixed teacher tree selected on training ranges.'))
    train=torch.load(FOLDER/'rows_0.pt',map_location='cpu',weights_only=False)
    x=torch.stack([r['x'] for r in train[:16]]).to(d);y=torch.stack([r['y'] for r in train[:16]]).to(d)
    q=LargeChoiceSearch(d,t,original,updates=16,extra_edges=16384,passes=2,selection_updates=16).solve(train[0]['history'],x,y)
    tree=q.e.tree;assert tree.e==recipe['edges'];del q;clean();rows=[];start=time.perf_counter()
    for begin in range(0,len(chosen),16):
        items=chosen[begin:begin+16];x=torch.stack([r['x'] for r in items]).to(d);y=torch.stack([r['y'] for r in items]).to(d)
        x/=x.sum(1,keepdim=True);y/=y.sum(1,keepdim=True)
        e=LargeChoiceEngine(tree,d,t,len(items),net=original,graph=True);e.compile(x,y);e.advance(1024)
        p,reach,v,br=e.inspect();mass=(y@d.T,x@d);joint=(x*mass[0]).sum(1)
        gap=sum((br[s][:,0]*(x,y)[s]).sum(1) for s in (0,1))/joint
        rows += [dict(r,x=x[i].cpu(),y=y[i].cpu(),actor=actor,v0=(v[0][i,0]/mass[0][i].clamp_min(1e-30)).cpu(),
            v1=(v[1][i,0]/mass[1][i].clamp_min(1e-30)).cpu(),local_gap=float(gap[i])) for i,r in enumerate(items)]
        event(stage='density_transfer_teacher',completed=len(rows),requested=len(chosen))
        e.close();del e,p,reach,v,br,x,y;clean()
    torch.save(rows,FOLDER/'transfer_rows.pt');ds=RangeData(d,rows,split_at=0)
    base=(original.call_utility+original.correction).clamp(-1,1);results=dict(roots=len(rows),teacher_seconds=time.perf_counter()-start,
        teacher_gap_mean=float(np.mean([r['local_gap'] for r in rows])),models={},recipe=read(FOLDER/'transfer_recipe.json'))
    baseline=None;bootstrap=np.random.default_rng(26112695).integers(len(rows),size=(10000,len(rows)))
    for name in ('original','dense_512','conditional_512','game_512','actor2_opponent2','actor4_opponent4','routed_fixed','routed_residual'):
        net=load_model(name,d,t,base,original);metrics=ds.metrics(net,ds.valid)
        pred=net.predict(ds.last,ds.x,ds.y,ds.actor);mse=((pred-ds.target).square()*ds.posterior).sum(1).cpu().numpy()
        if baseline is None:baseline=mse.copy()
        diff=np.sqrt(mse[bootstrap].mean(1))-np.sqrt(baseline[bootstrap].mean(1))
        results['models'][name]=dict(metrics=metrics,difference_vs_original=float(np.sqrt(mse.mean())-np.sqrt(baseline.mean())),
            difference_ci95=np.quantile(diff,[.025,.975]).tolist(),mse=mse.tolist())
        atomic(OUT/'density_transfer.json',results);event(stage='density_transfer_score',arm=name,rmse=metrics['weighted_rmse'])
        if hasattr(net,'clear'):net.clear()
        if name!='original':del net
        clean()
    atomic(OUT/'queue.json',dict(stage='complete',note='Finite density, structural and fresh-range transfer tests complete. No whole-game policy promoted.'))
    event(stage='density_transfer_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        old=read(OUT/'density_transfer_launch.json');assert not(old and same(old))
        with (OUT/'density_transfer.log').open('a') as f:
            q=subprocess.Popen([sys.executable,'-u','-m','scripts.check_pbs_density_transfer'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True,
                env=dict(os.environ,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))
        atomic(OUT/'density_transfer_launch.json',identity(q.pid));print(q.pid)
    else:
        try:
            while same(read(OUT/'routing_launch.json')):time.sleep(5)
            assert read(OUT/'queue.json').get('stage')=='complete'
            atomic(OUT/'queue.json',dict(stage='density_transfer',note='Fresh real belief states from histories outside the fitting range bank; no new fitting.'))
            run()
        except BaseException:
            event(stage='failed',error=traceback.format_exc());atomic(OUT/'queue.json',dict(stage='failed',error=traceback.format_exc()));raise
