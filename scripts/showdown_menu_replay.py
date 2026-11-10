"""Fresh whole games against a frozen early P2 response plus private leaf menu."""
import numpy as np
import torch


@torch.inference_mode()
def replay_menu(g,result,options,draws):
    """options: None=CALL, Game=fixed policy, D1Oracle=frozen receding D1."""
    count=len(draws);device=g.device;seat=1
    hand=torch.searchsorted(g.hand_cdf[seat],torch.as_tensor(draws[:,0].copy(),device=device))
    history=torch.zeros((count,g.k),device=device)
    belief=g.blockers[seat][hand].clone();belief/=belief.sum(1,keepdim=True)
    ids=torch.arange(count,device=device);out=torch.empty(count,device=device,dtype=torch.float64)
    u=torch.as_tensor(draws[:,1:],device=device);menu=torch.zeros(count,device=device,dtype=torch.long)
    for depth in range(g.k+1):
        if not len(ids):break
        actor=depth%2
        if depth==4 and len(options)>1:
            claims=torch.where(history.bool(),g.indices,g.k).sort(1).values[:,:4]
            menu=result['menu_actions'][g.hid(claims),hand].long()
        if actor==1:
            if depth<4:
                claims=torch.where(history.bool(),g.indices,g.k).sort(1).values[:,:depth]
                action=result['actions'][depth][g.hid(claims),hand].long()
            else:
                action=torch.zeros(len(ids),device=device,dtype=torch.long)
                for m,option in enumerate(options):
                    ix=(menu==m).nonzero().flatten()
                    if not len(ix) or option is None:continue
                    if hasattr(option,'actions'):action[ix]=option.actions(history[ix],hand[ix])
                    else:
                        p=option.actual_probs(history[ix],hand[ix],1).double();cdf=p.cumsum(1)
                        action[ix]=(cdf<=u[ids[ix],depth,None]*cdf[:,-1:]).sum(1).clamp_max(g.k)
        else:
            unique,inv=torch.unique(history,dim=0,return_inverse=True)
            p=g.probabilities(unique,0)[inv].double();p/=p.sum(-1,keepdim=True)
            masses=(p*belief[:,:,None]).sum(1);cdf=masses.cumsum(1)
            action=(cdf<=u[ids,depth,None]*cdf[:,-1:]).sum(1).clamp_max(g.k)
            belief*=p.gather(2,action[:,None,None].expand(-1,p.shape[1],1)).squeeze(2)
            belief/=belief.sum(1,keepdim=True)
        call=action==0
        if call.any():
            truth=g.truth[seat][hand[call]].gather(2,g.last(history[call])[:,None,None].expand(-1,belief.shape[1],1)).squeeze(2)
            out[ids[call]]=1-(belief[call]*(1-truth if actor==seat else truth)).sum(1)
        keep=~call
        ids,hand,history,belief,action,menu=(v[keep] for v in (ids,hand,history,belief,action,menu))
        if len(ids):history[torch.arange(len(ids),device=device),action-1]=1
    if len(ids):raise RuntimeError('Replay did not terminate')
    return out.cpu().numpy()
