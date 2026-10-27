"""Fresh paired replay of D1, optimized-first+D1, optimized-two+D1."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.cfr69_two_reply_attack import load_target,responder,deal_distribution
from scripts.run_cfr69_nested_table_first import write_json

@torch.inference_mode()
def play(policy,deals,draws,mode,attacker,lookup):
    e=policy.engine;n=len(deals);hands=torch.as_tensor(deals.astype(np.int64),device='cuda')
    hist=torch.zeros((n,69),device='cuda');last=torch.full((n,),-1,device='cuda',dtype=torch.long)
    ids=torch.arange(n,device='cuda');mass=torch.ones(n,device='cuda');win=torch.zeros(n,device='cuda')
    reaches=torch.zeros((n,2),device='cuda');end=torch.zeros(70,device='cuda');draws=torch.as_tensor(draws,device='cuda')
    for depth in range(70):
        if not len(ids):break
        if depth in (3,4):reaches[ids,depth-3]=mass
        if depth%2==0:
            probs=policy.probs(hist,last,hands[:,0],depth);call=probs[:,0]
        else:
            if depth==1 and mode!='D1':choices=attacker['first_one' if mode=='one' else 'first_two'][last,hands[:,1]]
            elif depth==3 and mode=='two':
                cs=hist.nonzero(as_tuple=True)[1].reshape(-1,3)
                choices=attacker['second'][lookup[cs[:,0],cs[:,1],cs[:,2]],hands[:,1]]
            else:choices=e._response_actions(hist,last,hands[:,1],depth,seat=1)
            call=(choices==-1).float()
        if depth:
            truth=e.truth[last,hands[:,0],hands[:,1]]
            win[ids]+=mass*call*(truth.float() if depth%2 else (~truth).float())
            end[depth]+=(mass*call).sum()
        mass*=1-call;keep=(mass>1e-12)&(last<68)
        if not bool(keep.any()):break
        if depth%2:nxt=choices[keep]
        else:
            pr=probs[keep,1:];u=draws[ids[keep],depth]*pr.sum(1)
            nxt=(pr.cumsum(1)<=u[:,None]).sum(1).clamp_max(68)
        assert bool((nxt>last[keep]).all())
        ids,hands,mass,hist=ids[keep],hands[keep],mass[keep],hist[keep]
        hist.scatter_(1,nxt[:,None],1);last=nxt
    return win.cpu().numpy(),reaches.cpu().numpy(),end.cpu().numpy()

def estimate(x):
    x=np.asarray(x,dtype=np.float64);mean=float(x.mean());half=float(1.96*x.std(ddof=1)/np.sqrt(len(x)))
    return dict(mean=mean,ci95=[mean-half,mean+half])

def evaluate(root,target,games=65536,batch=4096,seed=20268400):
    folder=Path(root)/target;out=folder/'evaluation';out.mkdir(exist_ok=True)
    p,_,_=load_target(root,target);br=responder(p);pairs,w=deal_distribution(p.spec,p.engine.hands)
    with np.load(folder/'attacker.npz') as data:att={k:torch.as_tensor(data[k].astype(np.int64),device='cuda') for k in data.files}
    from itertools import combinations
    ts=torch.tensor(list(combinations(range(69),3)),device='cuda');lookup=torch.full((69,69,69),-1,device='cuda',dtype=torch.long)
    lookup[ts[:,0],ts[:,1],ts[:,2]]=torch.arange(len(ts),device='cuda')
    results={};samples={};start=time.time()
    for mode in ('D1','one','two'):
        rng=np.random.default_rng(seed);wins=[];reaches=[];ends=np.zeros(70,np.float64);t=time.time()
        for at in range(0,games,batch):
            n=min(batch,games-at);deal=pairs[rng.choice(len(pairs),n,p=w)];draws=rng.random((n,70),dtype=np.float32)
            x,r,end=play(p,deal,draws,mode,att,lookup);wins.append(x);reaches.append(r);ends+=end
            write_json(folder/'progress.json',dict(status='evaluating',mode=mode,completed=at+n,total=games,seconds=time.time()-t))
        x=np.concatenate(wins);r=np.concatenate(reaches);s=estimate(x)
        results[mode]=dict(p1_win=s['mean'],p1_win_ci95=s['ci95'],games=games,seconds=time.time()-t,
            reach_p2_second=estimate(r[:,0]),reach_p1_third=estimate(r[:,1]),termination_depth_mass=(ends/games).tolist())
        samples[mode]=x;np.savez(out/f'{mode}_samples.npz',p1_win=x,reaches=r)
        write_json(out/'metrics.json',results)
        print(json.dumps({mode:results[mode]}),flush=True)
    differences={f'{a}_minus_{b}':estimate(samples[a]-samples[b]) for a,b in [('one','D1'),('two','D1'),('two','one')]}
    write_json(out/'paired.json',differences);write_json(out/'sampling.json',dict(seed=seed,games=games,batch=batch,seconds=time.time()-start))
    write_json(folder/'progress.json',dict(status='complete',completed=games,total=games))
    return results

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--target',required=True)
    ap.add_argument('--games',type=int,default=65536);ap.add_argument('--batch',type=int,default=4096)
    ap.add_argument('--seed',type=int,default=20268400);a=ap.parse_args();torch.set_num_threads(1);evaluate(**vars(a))
