"""Bounded cold fit: share scalar continuation payoffs across hands/claims."""
import argparse,gc,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs55_runtime import SPEC
from liars_poker.env import rules_for_spec
from scripts.pbs_sog_learning_lab import model,FitData
from scripts.pbs_sog_shared_payoff import SharedPayoff
from scripts.screen_pbs_sog_matrix_fit import metric
from scripts.run_pbs_sog import atomic,save
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')


def log(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    atomic(OUT/'shared_payoff_status.json',v)
    with (OUT/'shared_payoff_events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)


def main(a):
    d,t,c=setup();torch.manual_seed(211101);rules=rules_for_spec(SPEC)
    categories=list(dict.fromkeys(kind for kind,_ in rules.claims));features=d.new_zeros(len(rules.claims),len(c[0])+1+len(categories))
    for k,(kind,_) in enumerate(rules.claims):
        for rank,count in rules.claim_requirements(k):features[k,rank-1]=count/4
        features[k,len(c[0])]=k/(len(rules.claims)-1)
        features[k,len(c[0])+1+categories.index(kind)]=1
    rows=[]
    for name in ('labels.pt','expanded_labels.pt','query_coverage_labels.pt'):
        rows.extend(torch.load(OUT/name,map_location='cpu',weights_only=False))
    data=FitData(model(d,t,c,'small'),rows);original=data.valid[data.valid<1024]
    net=SharedPayoff(d,t,c,features,width=a.width);opt=torch.optim.Adam(net.parameters(),lr=a.lr,weight_decay=1e-6)
    start=time.perf_counter();completed=0
    for step in range(a.steps+1):
        if step in (0,250,1000,2000,4000) or step==a.steps:
            compiled=net.compiled(t)
            log(stage='fit',step=step,seconds=time.perf_counter()-start,parameters=sum(p.numel() for p in net.parameters()),
                train=metric(compiled,data,data.train),original_valid=metric(compiled,data,original),valid=metric(compiled,data,data.valid))
            del compiled
        if step==a.steps or time.perf_counter()-start>a.seconds:break
        ix=data.train[torch.randint(len(data.train),(a.batch,),device=d.device)]
        pred=net.predict(data.last[ix],data.x[ix],data.y[ix],data.actor[ix],bounded=False)
        loss=(torch.nn.functional.smooth_l1_loss(pred,data.target[ix],reduction='none')*data.weights[ix]).sum(1).mean()
        assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.);assert torch.isfinite(norm)
        opt.step();completed=step+1
    compiled=net.compiled(t);valid=metric(compiled,data,original)
    ids=data.valid[:32]
    with torch.no_grad():
        torch.testing.assert_close(compiled.predict(data.last[ids],data.x[ids],data.y[ids],data.actor[ids]),
            net.predict(data.last[ids],data.x[ids],data.y[ids],data.actor[ids]),rtol=2e-5,atol=2e-6)
    tag=f'shared_payoff_w{a.width}'
    save(OUT/f'{tag}.pt',dict(arch='matrix_choice',model={'correction':compiled.correction.detach().cpu()},
        source_model={k:v.detach().cpu() for k,v in net.state_dict().items()},steps=completed,config=vars(a),
        valid=dict(weighted_rmse=valid),parameterization='one shared scalar payoff network; exact CALL option in search'))
    log(stage='complete',model=tag,steps=completed,seconds=time.perf_counter()-start,original_valid=valid)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--width',type=int,default=32);p.add_argument('--steps',type=int,default=4000)
    p.add_argument('--seconds',type=int,default=300);p.add_argument('--batch',type=int,default=64);p.add_argument('--lr',type=float,default=.003)
    try:main(p.parse_args())
    except Exception:log(stage='failed',error=traceback.format_exc());raise
