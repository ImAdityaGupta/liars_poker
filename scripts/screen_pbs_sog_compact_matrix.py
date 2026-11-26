"""Fit a smaller coherent continuation game, using deterministic hand features.

The fitted object remains a fixed payoff matrix per latest claim. The policy
search therefore uses the same explicit continuation CFR implementation; this
changes statistical sharing across hands, not the search algorithm.
"""
import argparse,gc,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from torch import nn
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_sog_learning_lab import model,FitData
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
from scripts.screen_pbs_sog_matrix_fit import metric
from scripts.run_pbs_sog import atomic,save
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')


def hand_features(c):
    """Bias and per-rank exact multiplicities; no hidden opponent information."""
    return torch.cat((torch.ones_like(c[:,:1]),torch.nn.functional.one_hot(c.long(),5).to(c).flatten(1)),1)


class FeatureMatrix(nn.Module):
    def __init__(self,d,t,c):
        super().__init__();self.register_buffer('deal',d)
        self.register_buffer('call_utility',1-2*t.permute(2,0,1))
        self.register_buffer('features',hand_features(c))
        self.weights=nn.Parameter(d.new_zeros(t.shape[-1],self.features.shape[1],self.features.shape[1]))

    def correction(self):
        return (self.features[None]@self.weights)@self.features.T

    def predict(self,last,x,y,actor,bounded=True):
        u=self.call_utility[last]+((self.features[None]@self.weights[last])@self.features.T)
        if bounded:u=u.clamp(-1,1)
        u=u*self.deal[None];exact=self.call_utility[last]*self.deal[None]
        own=torch.where(actor[:,None]==0,x,y);other=torch.where(actor[:,None]==0,y,x)
        vc=torch.bmm(exact,other[:,:,None]).squeeze(-1)
        vl=torch.bmm(u,other[:,:,None]).squeeze(-1)
        choose=(vl>=vc).to(x.dtype)
        va=torch.maximum(vc,vl)/(other@self.deal.T).clamp_min(1e-30)
        vo=-(torch.bmm((own*choose)[:,None],u)+torch.bmm((own*(1-choose))[:,None],exact)).squeeze(1)
        vo=vo/(own@self.deal).clamp_min(1e-30)
        return torch.cat((torch.where(actor[:,None]==0,va,vo),torch.where(actor[:,None]==0,vo,va)),1)


def log(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    atomic(OUT/'compact_matrix_status.json',v)
    with (OUT/'compact_matrix_events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)


def main(a):
    d,t,c=setup();rows=[]
    for name in ('labels.pt','expanded_labels.pt','query_coverage_labels.pt'):
        rows.extend(torch.load(OUT/name,map_location='cpu',weights_only=False))
    data=FitData(model(d,t,c,'small'),rows);original=data.valid[data.valid<1024]
    for lr in a.rates:
        torch.manual_seed(211101);net=FeatureMatrix(d,t,c);opt=torch.optim.Adam(net.parameters(),lr=lr)
        start=time.perf_counter()
        for step in range(a.steps+1):
            if step in (0,250,1000,2000,4000) or step==a.steps:
                log(stage='fit',lr=lr,step=step,steps=a.steps,parameters=sum(p.numel() for p in net.parameters()),
                    seconds=time.perf_counter()-start,train=metric(net,data,data.train),
                    original_valid=metric(net,data,original),valid=metric(net,data,data.valid))
            if step==a.steps:break
            ix=data.train[torch.randint(len(data.train),(128,),device=d.device)]
            raw=net.predict(data.last[ix],data.x[ix],data.y[ix],data.actor[ix],bounded=False)
            loss=(torch.nn.functional.smooth_l1_loss(raw,data.target[ix],reduction='none')*data.weights[ix]).sum(1).mean()
            loss=loss+a.ridge*net.weights.square().mean()
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        with torch.no_grad():
            compiled=ChoiceMatrixValue(d,t);compiled.correction.copy_(net.correction());compiled.prepare()
            ids=data.valid[:128]
            torch.testing.assert_close(compiled.predict(data.last[ids],data.x[ids],data.y[ids],data.actor[ids]),
                                       net.predict(data.last[ids],data.x[ids],data.y[ids],data.actor[ids]),rtol=1e-5,atol=2e-6)
            tag=f'compact_matrix_{a.steps}_lr{lr:g}'
            save(OUT/(tag+'.pt'),dict(arch='matrix_choice',model={'correction':compiled.correction.cpu()},
                valid=dict(weighted_rmse=metric(net,data,original)),steps=a.steps,lr=lr,ridge=a.ridge,
                parameterization='bias plus exact per-rank multiplicity bilinear features',
                feature_weights=net.weights.detach().cpu()))
        del net,opt,compiled;gc.collect();torch.cuda.empty_cache()
    log(stage='complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=4000)
    p.add_argument('--rates',type=float,nargs='+',default=[.001,.003]);p.add_argument('--ridge',type=float,default=.001)
    try:main(p.parse_args())
    except Exception:log(stage='failed',error=traceback.format_exc());raise
