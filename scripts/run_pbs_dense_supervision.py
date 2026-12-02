"""Finite matched vector-versus-payoff supervision experiment on fresh solves."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import numpy as np
import torch
from scripts.run_pbs_context_research import ROOT,OUT,setup,atomic,event,clean,read
from scripts.pbs_large_search import LargeChoiceSearch
from scripts.pbs_teacher_payoff_matrix import extract
from scripts.pbs_m_refit import MatrixData
from scripts.pbs_context_m import ContextM
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
from scripts.control_pbs_leaf_study import identity,same

FOLDER=OUT/'dense_supervision'


@torch.no_grad()
def collect():
    d,t,c,net=setup();FOLDER.mkdir(exist_ok=True)
    source=torch.load(OUT/'broader_data/rows.pt',map_location='cpu',weights_only=False)
    histories=sorted({r['history'] for r in source});rng=np.random.default_rng(26112677)
    # Half of the existing broader histories, with all four variants together.
    selected={histories[int(i)] for i in rng.choice(len(histories),128,replace=False)}
    inputs=[r for r in source if r['history'] in selected]
    groups={}
    for r in inputs:groups.setdefault((r['actor'],r['last']),[]).append(r)
    files=[];done=0;start=time.perf_counter()
    recipe=dict(histories=128,rows=len(inputs),batch=16,teacher_updates=512,
        extra_edges=16384,passes=2,selection_updates=16,seed=26112677,
        target='Full fixed-profile payoff plus both normalized value vectors and root action values',
        caveat='Approximate independently solved teachers with original M distant leaves; matrix entries are not independent observations.')
    if (FOLDER/'recipe.json').exists():assert read(FOLDER/'recipe.json')==recipe
    atomic(FOLDER/'recipe.json',recipe)
    event(stage='dense_supervision_start',completed=0,requested=len(inputs))
    for (actor,last),group in sorted(groups.items()):
        for begin in range(0,len(group),16):
            path=FOLDER/f'batch_a{actor}_c{last}_{begin}.pt';items=group[begin:begin+16]
            if path.exists():files.append(path.name);done+=len(items);continue
            x=torch.stack([r['x'] for r in items]).to(d);y=torch.stack([r['y'] for r in items]).to(d)
            def progress(v):event(stage='dense_supervision_teacher',completed=done,requested=len(inputs),**v)
            q=LargeChoiceSearch(d,t,net,updates=512,extra_edges=16384,passes=2,selection_updates=16,progress=progress).solve(items[0]['history'],x,y)
            mass=(y@d.T,x@d);v=[q.values[s][:,0]/mass[s].clamp_min(1e-30) for s in (0,1)]
            joint=(x*mass[0]).sum(1);gap=sum((q.br[s][:,0]*(x,y)[s]).sum(1) for s in (0,1))/joint
            payoff,checks=extract(q,net)
            recovered=[torch.bmm(payoff*d,y[:,:,None]).squeeze(-1)/mass[0].clamp_min(1e-30),
                       -torch.bmm(x[:,None],payoff*d).squeeze(1)/mass[1].clamp_min(1e-30)]
            for a,b in zip(v,recovered):torch.testing.assert_close(a,b,atol=5e-5,rtol=5e-4)
            target=payoff if actor==0 else -payoff.transpose(1,2)
            leaf=q.e.leaves(q.reach,actor) if len(q.e.tree.boundary) else None
            _,aq=q.e.backup(q.p,q.reach,actor,leaf)
            edges=torch.arange(int(q.e.tree.offsets[0]),int(q.e.tree.offsets[0]+q.e.tree.degrees[0]),device=d.device);local=q.e.tree.local[edges]
            rq=aq[:,local].transpose(1,2)/mass[actor][:,:,None].clamp_min(1e-30);rp=q.p[actor][:,local].transpose(1,2)
            rows=[dict(r,v0=v[0][i].cpu().clone(),v1=v[1][i].cpu().clone(),root_q=rq[i].half().cpu().clone(),
                root_policy=rp[i].half().cpu().clone(),root_columns=q.e.tree.column[edges].cpu().clone(),local_gap=float(gap[i])) for i,r in enumerate(items)]
            torch.save(dict(rows=rows,matrices=target.half().cpu(),checks=checks),path)
            files.append(path.name);done+=len(items)
            atomic(FOLDER/'manifest.json',dict(files=files,completed=done,requested=len(inputs),seconds=time.perf_counter()-start))
            event(stage='dense_supervision_batch_done',completed=done,requested=len(inputs),teacher_gap_max=float(gap.max()))
            del q,payoff,target,rq,rp,aq,leaf,v,recovered,x,y;clean()
    atomic(FOLDER/'manifest.json',dict(files=files,completed=done,requested=len(inputs),seconds=time.perf_counter()-start))


def fit():
    d,t,c,original=setup();base=(original.call_utility+original.correction).clamp(-1,1).detach()
    rows=[];targets=[]
    for name in read(FOLDER/'manifest.json')['files']:
        item=torch.load(FOLDER/name,map_location='cpu',weights_only=False);rows+=item['rows'];targets.append(item['matrices'])
    target_matrix=torch.cat(targets).to(d);ds=MatrixData(d,rows)
    frontier=MatrixData(d,torch.load(OUT.parent/'matrix_refit_20261125/frontier_rows.pt',map_location='cpu',weights_only=False))
    result={}
    for kind,loss_kind in [('dense','vector'),('dense','matrix'),('row2','matrix'),('global4','matrix')]:
        name=kind+'_'+loss_kind;torch.manual_seed(261126);gen=torch.Generator(device=d.device).manual_seed(26112677)
        if kind=='dense':net=ChoiceMatrixValue(d,t);net.correction.data.copy_(original.correction)
        else:net=ContextM(d,t,base,kind).to(d.device)
        opt=torch.optim.Adam(net.parameters(),lr=.0003);best=None;curve=[];start=time.perf_counter()
        def matrix(last,x,y,actor):
            if kind=='dense':return (net.call_utility+net.correction).clamp(-1,1)[last]
            own=torch.where(actor[:,None]==0,x,y);other=torch.where(actor[:,None]==0,y,x)
            g=net.gate(last,own,other)
            return (net.matrices()[last]*g.permute(0,2,1)[:,:,:,None]).sum(1)
        for step in range(8001):
            if step in (0,500,2000,4000,8000):
                with torch.no_grad():
                    m=ds.metrics(net,ds.valid);old=frontier.metrics(net,frontier.valid)
                    actual=torch.tensor([i for i in ds.valid.cpu().tolist() if ds.rows[i]['variant']==0],device=d.device)
                    encountered=ds.metrics(net,actual)
                row=dict(step=step,metrics=m,encountered=encountered,original_frontier=old,seconds=time.perf_counter()-start)
                curve.append(row);event(stage='dense_supervision_fit',arm=name,target=8000,**row)
                if best is None or m['weighted_rmse']<best['metrics']['weighted_rmse']:
                    best=row
                    torch.save(dict(kind=kind,loss=loss_kind,step=step,state={k:v.detach().cpu() for k,v in net.state_dict().items()}),FOLDER/f'{name}.pt')
                result[name]=dict(best=best,curves=curve);atomic(OUT/'dense_supervision_fit.json',result)
            if step==8000:break
            ix=ds.train[torch.randint(len(ds.train),(32,),generator=gen,device=d.device)]
            last,x,y,actor=ds.last[ix],ds.x[ix],ds.y[ix],ds.actor[ix]
            if loss_kind=='vector':
                pred=net.predict(last,x,y,actor);loss=((pred-ds.target[ix]).square()*ds.weights[ix]).sum(1).mean()
            else:
                pred=matrix(last,x,y,actor);own=torch.where(actor[:,None]==0,x,y);other=torch.where(actor[:,None]==0,y,x)
                posterior=own[:,:,None]*other[:,None]*d;posterior/=posterior.sum((1,2),keepdim=True).clamp_min(1e-30)
                weights=.5*posterior+.5*d/d.sum()
                loss=((pred-target_matrix[ix]).square()*weights).sum((1,2)).mean()
            matrices=(net.call_utility+net.correction).clamp(-1,1)[:,None] if kind=='dense' else net.matrices()
            loss=loss+.001*(matrices-base[:,None]).square().mean()
            assert bool(torch.isfinite(loss))
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
            with torch.no_grad():
                if kind=='dense':net.correction.copy_((net.call_utility+net.correction).clamp(-1,1)-net.call_utility)
                else:net.experts.clamp_(-1,1)
        del net,opt;clean()
    atomic(OUT/'queue.json',dict(stage='complete',note='Matched dense-payoff versus vector supervision complete; no whole-game policy built.'))
    event(stage='dense_supervision_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        assert read(OUT/'queue.json').get('stage')=='complete'
        old=read(OUT/'dense_supervision_launch.json');assert not(old and same(old))
        with (OUT/'dense_supervision.log').open('a') as f:
            q=subprocess.Popen([sys.executable,'-u','-m','scripts.run_pbs_dense_supervision'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True,env=dict(os.environ,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))
        atomic(OUT/'dense_supervision_launch.json',identity(q.pid));print(q.pid)
    else:
        try:
            atomic(OUT/'queue.json',dict(stage='dense_supervision',note='512 independently solved PBSs with full payoff targets; then four matched fitting arms. Finite study.'))
            collect();fit()
        except BaseException:event(stage='failed',error=traceback.format_exc());atomic(OUT/'queue.json',dict(stage='failed',error=traceback.format_exc()));raise
