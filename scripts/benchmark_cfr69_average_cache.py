"""Compare identical frozen-replay O4 fits, with and without GPU cached rows."""
import argparse,copy,gc,json,math,subprocess,sys,time
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from liars_poker.algo.deep_cfr import DeviceReservoirBuffer
from liars_poker.policies.neural import NeuralMLP
from liars_poker.training.frozen_strategy_samples import FrozenStrategySamples
from liars_poker.training.average_policy_refit import atomic_json


def main(a):
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    scratch=Path('/dev/shm/cfr69_average_cache_benchmark.pt')
    try:
        subprocess.run(['zstd','-dq','-f',str(a.run/'latest_checkpoint.pt.zst'),'-o',str(scratch)],check=True)
        state=torch.load(scratch,map_location='cpu',weights_only=False)
    finally:scratch.unlink(missing_ok=True)
    results=[]
    # Reserve the measured live trainer allocation so the cache's memory test
    # and matmul workspace availability resemble actual publication.
    ballast=torch.empty(16*1024**3,dtype=torch.uint8,device='cuda')
    for seat in (0,1):
        s=state['strategy_buffers'][seat]
        buf=SimpleNamespace(size=s['size'],device=torch.device('cpu'),
            features=s['features'],targets=s['targets'],legal_masks=s['legal_masks'],weights=s['weights'])
        buf.sample=lambda n: DeviceReservoirBuffer.sample(buf,n)
        reference=None
        for cache in (False,True):
            model=NeuralMLP(75,70,hidden_sizes=state['config']['strategy_hidden_sizes']).cuda()
            model.load_state_dict(state['strategy_nets'][seat])
            opt=torch.optim.Adam(model.parameters(),lr=1e-3)
            opt.load_state_dict(copy.deepcopy(state['strategy_optimizers'][seat]))
            sampler=FrozenStrategySamples(buf) if cache else None
            torch.manual_seed(729001+seat)
            torch.cuda.synchronize();start=time.perf_counter()
            for step in range(a.steps):
                lr=1e-5+.5*(1e-3-1e-5)*(1+math.cos(math.pi*step/4999))
                for g in opt.param_groups:g['lr']=lr
                x,y,mask,w=sampler.sample(16384) if cache else tuple(v.cuda() for v in buf.sample(16384))
                w=w/w.mean().clamp_min(1e-8)
                loss=(-(y*torch.log_softmax(model(x).masked_fill(~mask,-1e9),1)).sum(1)*w).mean()
                opt.zero_grad(set_to_none=True);loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                if not torch.isfinite(loss) or not torch.isfinite(norm):raise FloatingPointError('Nonfinite fit')
                opt.step()
            torch.cuda.synchronize();elapsed=time.perf_counter()-start
            params={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            if reference is None:reference=params
            else:
                for k in params:assert torch.equal(reference[k],params[k]),k
            result=dict(seat=seat,mode='gpu_cache' if cache else 'original',steps=a.steps,
                seconds=elapsed,ms_per_step=1000*elapsed/a.steps,rows=buf.size,
                copy_seconds=sampler.copy_seconds if cache else 0,
                cached=sampler.cached if cache else False,identical_weights=True,
                projected_full_fit_s=elapsed*5000/a.steps+(sampler.copy_seconds if cache else 0))
            results.append(result);print(json.dumps(result),flush=True)
            del sampler,model,opt,x,y,mask,w,loss,norm;gc.collect();torch.cuda.empty_cache()
    atomic_json(a.out,dict(iteration=state['iteration'],results=results))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=300)
    main(p.parse_args())
