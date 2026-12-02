"""Concentrated-data test of one fixed Bayesian continuation game.

Fresh synthetic but valid reach factors interpolate empirical ranges. A fixed
teacher tree removes changing action sets as a confound. This tests in-family
range generalization, not transfer to new histories or whole-game strength.
"""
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
from scripts.pbs_m_refit import MatrixData
from scripts.pbs_large_search import LargeChoiceSearch
from scripts.pbs_large_choice import LargeChoiceEngine
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
from scripts.pbs_context_m import ContextM
from scripts.pbs_bayesian_leaf import BayesianLeaf

FOLDER=OUT/'density'


class RangeData:
    metrics=MatrixData.metrics
    def __init__(self,d,rows,split_at=512):
        self.rows=rows;self.x=torch.stack([r['x'] for r in rows]).to(d);self.y=torch.stack([r['y'] for r in rows]).to(d)
        self.x/=self.x.sum(1,keepdim=True);self.y/=self.y.sum(1,keepdim=True)
        self.target=torch.stack([torch.cat((r['v0'],r['v1'])) for r in rows]).to(d)
        self.actor=torch.tensor([r['actor'] for r in rows],device=d.device)
        self.last=torch.tensor([r['last'] for r in rows],device=d.device)
        self.ply=torch.tensor([r['history'].bit_count() for r in rows],device=d.device);self.reach=d.new_ones(len(rows))
        m0,m1=self.y@d.T,self.x@d;joint=(self.x*m0).sum(1,keepdim=True)
        self.support=torch.cat((m0>1e-30,m1>1e-30),1)
        self.posterior=torch.cat((self.x*m0,self.y*m1),1)/joint/2
        uniform=torch.cat(((m0>1e-30)/(m0>1e-30).sum(1,keepdim=True),(m1>1e-30)/(m1>1e-30).sum(1,keepdim=True)),1)/2
        self.weights=.5*uniform+.5*self.posterior
        split_at=min(split_at,len(rows))
        self.train=torch.arange(split_at,device=d.device);self.valid=torch.arange(split_at,len(rows),device=d.device)


@torch.no_grad()
def collect(d,t,c,original):
    source=torch.load(OUT/'broader_data/rows.pt',map_location='cpu',weights_only=False)
    groups={}
    for r in source:
        if r['variant']==0 and 15<=r['last']<=40:groups.setdefault((r['actor'],r['last']),[]).append(r)
    (actor,last),anchors=max(sorted(groups.items()),key=lambda kv:len({r['history'] for r in kv[1]}))
    anchors=list({r['history']:r for r in anchors}.values());history=anchors[0]['history']
    rng=np.random.default_rng(26112691);bankx=torch.stack([r['x'] for r in anchors]);banky=torch.stack([r['y'] for r in anchors])
    counts=c.cpu().float();inputs=[]
    for i in range(640):
        ranges=[]
        for bank in (bankx,banky):
            ids=rng.integers(len(bank),size=4);w=torch.from_numpy(rng.dirichlet(np.ones(4))).float()
            v=(bank[ids]*w[:,None]).sum(0)
            tilt=counts@torch.from_numpy(rng.normal(size=counts.shape[1])).float()
            tilt=(tilt-tilt.mean())/tilt.std().clamp_min(1e-6)
            v*=torch.exp(float(rng.uniform(0,.7))*tilt.clamp(-3,3));v=v.pow(float(rng.uniform(.7,1.3)));v/=v.sum()
            ranges.append(v)
        inputs.append(dict(x=ranges[0],y=ranges[1],actor=actor,last=last,history=history,sample_id=i))
    # Tree selection uses only training ranges, then it is frozen for every
    # independent teacher solve and both data budgets.
    x=torch.stack([r['x'] for r in inputs[:16]]).to(d);y=torch.stack([r['y'] for r in inputs[:16]]).to(d)
    q=LargeChoiceSearch(d,t,original,updates=16,extra_edges=16384,passes=2,selection_updates=16).solve(history,x,y)
    tree=q.e.tree;del q;clean()
    recipe=dict(actor=actor,last=last,empirical_histories=len(anchors),train=512,validation=128,
        updates=512,edges=tree.e,batch=32,seed=26112691,
        caveat='Validation has fresh mixture/tilt seeds from the SAME empirical range bank, not unseen anchor histories or a whole-game test.')
    atomic(FOLDER/'recipe.json',recipe);output=[];start=time.perf_counter();stability=[]
    for begin in range(0,len(inputs),32):
        path=FOLDER/f'rows_{begin}.pt'
        if path.exists():output+=torch.load(path,map_location='cpu',weights_only=False);continue
        items=inputs[begin:begin+32];x=torch.stack([r['x'] for r in items]).to(d);y=torch.stack([r['y'] for r in items]).to(d)
        e=LargeChoiceEngine(tree,d,t,len(items),net=original,graph=True);e.compile(x,y);e.advance(512)
        p,reach,v,br=e.inspect();mass=(y@d.T,x@d);joint=(x*mass[0]).sum(1)
        target=[v[s][:,0]/mass[s].clamp_min(1e-30) for s in (0,1)]
        gaps=sum((br[s][:,0]*(x,y)[s]).sum(1) for s in (0,1))/joint
        new=[dict(r,v0=target[0][i].cpu().clone(),v1=target[1][i].cpu().clone(),local_gap=float(gaps[i])) for i,r in enumerate(items)]
        if begin in (0,512):
            e.advance(512);pp,rr,vv,bb=e.inspect()
            delta=[vv[s][:,0]/mass[s].clamp_min(1e-30)-target[s] for s in (0,1)]
            drift=sum((delta[s].square()*(x,y)[s]*mass[s]/joint[:,None]).sum(1).mean() for s in (0,1))/2
            stability.append(dict(batch_start=begin,delta_512_1024=float(drift.sqrt()),gap_512_mean=float(gaps.mean())))
            del pp,rr,vv,bb,delta
        torch.save(new,path);output+=new
        atomic(OUT/'density_collection.json',dict(**recipe,completed=len(output),seconds=time.perf_counter()-start,stability=stability))
        event(stage='density_collection',completed=len(output),requested=len(inputs),last=last,teacher_gap=float(gaps.mean()))
        e.close();del e,p,reach,v,br,target,x,y;clean()
    return output


def fit(d,t,c,original,rows):
    ds=RangeData(d,rows);base=(original.call_utility+original.correction).clamp(-1,1).detach()
    claim=int(ds.last[0]);results={}
    for name,kind,count in [('dense_512','dense',512),('conditional_128','global4',128),('conditional_512','global4',512),('game_512','game',512)]:
        torch.manual_seed(261126);gen=torch.Generator(device=d.device).manual_seed(26112691)
        if kind=='dense':net=ChoiceMatrixValue(d,t);net.correction.data.copy_(original.correction)
        elif kind=='game':net=BayesianLeaf(d,t,base,updates=64)
        else:net=ContextM(d,t,base,kind).to(d.device)
        opt=torch.optim.Adam(net.parameters(),lr=.0003);curve=[];start=time.perf_counter();best=None
        for step in range(8001):
            if step in (0,500,2000,4000,8000):
                with torch.no_grad():metrics={k:ds.metrics(net,ix) for k,ix in [('train',ds.train[:count]),('valid',ds.valid)]}
                row=dict(step=step,metrics=metrics,seconds=time.perf_counter()-start);curve.append(row)
                if best is None or metrics['valid']['weighted_rmse']<best['metrics']['valid']['weighted_rmse']:
                    best=row
                    # Compact single-claim artifact; keep untouched claims in
                    # the original source model instead of duplicating them.
                    state={}
                    for key,value in net.state_dict().items():
                        if key in ('deal','call_utility'):continue
                        indexed=key in ('correction','experts','claim.weight','hand_weights','hand_bias')
                        state[key]=(value[claim:claim+1] if indexed else value).detach().cpu().clone()
                    torch.save(dict(kind=kind,claim=claim,state=state,step=step),FOLDER/f'{name}.pt')
                results[name]=dict(best=best,curves=curve,train_positions=count)
                atomic(OUT/'density_fit.json',results)
                event(stage='density_fit',arm=name,step=step,target=8000,train_rmse=metrics['train']['weighted_rmse'],valid_rmse=metrics['valid']['weighted_rmse'])
            if step==8000:break
            ix=ds.train[torch.randint(count,(64,),generator=gen,device=d.device)]
            pred=net.predict(ds.last[ix],ds.x[ix],ds.y[ix],ds.actor[ix])
            loss=((pred-ds.target[ix]).square()*ds.weights[ix]).sum(1).mean()
            m=(net.call_utility+net.correction).clamp(-1,1)[claim,None] if kind=='dense' else net.experts[claim]
            loss=loss+.001*(m-base[claim,None]).square().mean()
            assert bool(torch.isfinite(loss))
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
            with torch.no_grad():
                if kind=='dense':net.correction.copy_((net.call_utility+net.correction).clamp(-1,1)-net.call_utility)
                else:net.experts.clamp_(-1,1)
        if hasattr(net,'clear'):net.clear()
        del net,opt;clean()


def run():
    FOLDER.mkdir(exist_ok=True);d,t,c,original=setup();rows=collect(d,t,c,original);fit(d,t,c,original,rows)
    atomic(OUT/'queue.json',dict(stage='complete',note='Concentrated-data test complete. Results are interpolation within one range family, not a promoted whole-game policy.'))
    event(stage='density_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        assert read(OUT/'queue.json').get('stage')=='complete'
        old=read(OUT/'density_launch.json');assert not(old and same(old))
        with (OUT/'density.log').open('a') as f:
            q=subprocess.Popen([sys.executable,'-u','-m','scripts.probe_pbs_data_density'],cwd=ROOT,stdin=subprocess.DEVNULL,
                stdout=f,stderr=f,start_new_session=True,env=dict(os.environ,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))
        atomic(OUT/'density_launch.json',identity(q.pid));print(q.pid)
    else:
        try:
            atomic(OUT/'queue.json',dict(stage='density',note='640 PBSs for one fixed claim/tree; compare data density and model structure. Finite study.'))
            run()
        except BaseException:
            event(stage='failed',error=traceback.format_exc());atomic(OUT/'queue.json',dict(stage='failed',error=traceback.format_exc()));raise
