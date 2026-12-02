"""Test soft range routing fitted on training inputs, without expert starvation."""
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
from scripts.pbs_context_m import ContextM,check_model


class RoutedContext(ContextM):
    def __init__(self,d,t,base,stats,residual=False):
        super().__init__(d,t,base,'global4');self.residual=residual
        for name,value in stats.items():self.register_buffer('routing_'+name,value)
        with torch.no_grad():self.head.weight.zero_();self.head.bias.zero_()

    def gate(self,last,own,other):
        own=own/own.sum(-1,keepdim=True).clamp_min(1e-30);other=other/other.sum(-1,keepdim=True).clamp_min(1e-30)
        f=torch.log1p(self.h*torch.cat((own,other),-1))
        z=((f-self.routing_mean)/self.routing_scale)@self.routing_projection
        logits=-(z[:,None]-self.routing_centers).square().sum(-1)/self.routing_temperature
        if self.residual:
            embedding=self.claim.weight[last] if isinstance(last,int) else self.claim(last)
            hidden=torch.nn.functional.silu(self.context(f)+embedding)
            logits=logits+.5*self.head(hidden).tanh()
        return logits.softmax(-1)[:,None,:].expand(-1,self.h,-1)


@torch.no_grad()
def routing_stats(ds):
    x,y=ds.x[ds.train],ds.y[ds.train];h=x.shape[-1]
    actor=ds.actor[ds.train,None];own=torch.where(actor==0,x,y);other=torch.where(actor==0,y,x)
    features=torch.log1p(h*torch.cat((own,other),-1))
    mean=features.mean(0);scale=features.std(0).clamp_min(.1)
    standardized=(features-mean)/scale
    _,_,vh=torch.linalg.svd(standardized,full_matrices=False)
    projection=vh[:8].T.contiguous();z=standardized@projection
    centers=[z[z.square().sum(1).argmin()]]
    for _ in range(3):centers.append(z[(z[:,None]-torch.stack(centers)).square().sum(-1).min(1).values.argmax()])
    centers=torch.stack(centers)
    for _ in range(12):
        assignment=(z[:,None]-centers).square().sum(-1).argmin(1)
        centers=torch.stack([z[assignment==k].mean(0) if bool((assignment==k).any()) else centers[k] for k in range(4)])
    temperature=(z[:,None]-centers).square().sum(-1).min(1).values.median().clamp_min(.1)
    return dict(mean=mean,scale=scale,projection=projection,centers=centers,temperature=temperature)


def run():
    d,t,c,original=setup();rows=[]
    for path in sorted(FOLDER.glob('rows_*.pt'),key=lambda p:int(p.stem.split('_')[1])):
        rows+=torch.load(path,map_location='cpu',weights_only=False)
    ds=RangeData(d,rows);claim=int(ds.last[0]);stats=routing_stats(ds)
    base=(original.call_utility+original.correction).clamp(-1,1).detach();results={}
    for residual in (False,True):
        name='routed_residual' if residual else 'routed_fixed';torch.manual_seed(261126)
        gen=torch.Generator(device=d.device).manual_seed(26112691)
        net=RoutedContext(d,t,base,stats,residual).to(d.device)
        ix=ds.valid[:16];checks=check_model(net,ds.x[ix],ds.y[ix],ds.last[ix],ds.actor[ix])
        opt=torch.optim.Adam(net.parameters(),lr=.0003);curve=[];best=None;start=time.perf_counter()
        for step in range(8001):
            if step in (0,500,2000,4000,8000):
                with torch.no_grad():
                    metrics={k:ds.metrics(net,ix) for k,ix in [('train',ds.train),('valid',ds.valid)]}
                    g=net.gate(ds.last,ds.x,ds.y)[:,0]
                    routing=dict(mean=g.mean(0).cpu().tolist(),std=g.std(0).cpu().tolist(),entropy=float((-(g*g.clamp_min(1e-30).log()).sum(1)).mean()))
                row=dict(step=step,metrics=metrics,routing=routing,seconds=time.perf_counter()-start);curve.append(row)
                if best is None or metrics['valid']['weighted_rmse']<best['metrics']['valid']['weighted_rmse']:
                    best=row;state={}
                    for key,value in net.state_dict().items():
                        if key in ('deal','call_utility','call_payoff'):continue
                        indexed=key in ('experts','claim.weight','hand_weights','hand_bias')
                        state[key]=(value[claim:claim+1] if indexed else value).detach().cpu().clone()
                    torch.save(dict(kind=name,claim=claim,state=state,step=step),FOLDER/f'{name}.pt')
                results[name]=dict(best=best,curves=curve,checks=checks)
                atomic(OUT/'routing_fit.json',results)
                event(stage='routing_fit',arm=name,step=step,target=8000,valid_rmse=metrics['valid']['weighted_rmse'])
            if step==8000:break
            ix=ds.train[torch.randint(len(ds.train),(64,),generator=gen,device=d.device)]
            pred=net.predict(ds.last[ix],ds.x[ix],ds.y[ix],ds.actor[ix])
            loss=((pred-ds.target[ix]).square()*ds.weights[ix]).sum(1).mean()+.001*(net.experts[claim]-base[claim,None]).square().mean()
            assert bool(torch.isfinite(loss))
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
            with torch.no_grad():net.experts.clamp_(-1,1)
        del net,opt;clean()
    atomic(OUT/'queue.json',dict(stage='complete',note='Concentrated-data, richer-game and routing tests complete. No whole-game promotion.'))
    event(stage='routing_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        old=read(OUT/'routing_launch.json');assert not(old and same(old))
        with (OUT/'routing.log').open('a') as f:
            q=subprocess.Popen([sys.executable,'-u','-m','scripts.probe_pbs_noncollapsed_routing'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True,
                env=dict(os.environ,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))
        atomic(OUT/'routing_launch.json',identity(q.pid));print(q.pid)
    else:
        try:
            while same(read(OUT/'multiaction_launch.json')):time.sleep(5)
            assert read(OUT/'queue.json').get('stage')=='complete'
            atomic(OUT/'queue.json',dict(stage='routing',note='Use all four experts via training-input-only soft clustering, then a bounded learned routing correction.'))
            run()
        except BaseException:
            event(stage='failed',error=traceback.format_exc());atomic(OUT/'queue.json',dict(stage='failed',error=traceback.format_exc()));raise
