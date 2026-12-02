"""Exact public-prefix integration for a frozen opening versus its actual D1.

Stop BEFORE any query requiring a defender row outside that opening. Remaining
probability is an explicit frontier, never discarded or valued using M.
"""
from collections import defaultdict
from dataclasses import dataclass
import time
import numpy as np
import torch


class FrozenOpeningRows:
    def __init__(self, plan, seat, device):
        self.plan, self.seat, self.device = plan, seat, device
        self.k = plan.k
        self.p = plan.p[seat][0].to(device)
        self.h = self.p.shape[-1]
        self.offsets = plan.offsets.numpy()
        self.degrees = plan.degrees.numpy()
        self.columns = plan.columns.numpy()
        self.local = plan.local.numpy()

    def covers(self, history):
        return history.bit_length() == self.k or self.plan.covers(history, self.seat)

    def rows(self, histories):
        out = torch.zeros(len(histories), self.h, self.k+1, device=self.device, dtype=self.p.dtype)
        batches, edges, cols = [], [], []
        for i, history in enumerate(histories):
            if history.bit_length() == self.k:
                out[i,:,0] = 1
                continue
            assert self.covers(history), 'Exact integration must not invoke a later solve'
            node = self.plan.index[history]
            start, degree = self.offsets[node], self.degrees[node]
            batches.extend([i]*degree)
            edges.extend(self.local[start:start+degree])
            cols.extend(self.columns[start:start+degree])
        if edges:
            bb, ee, cc = [torch.as_tensor(v, device=self.device, dtype=torch.long) for v in (batches,edges,cols)]
            out.permute(0,2,1)[bb,cc] = self.p[ee]
        return out.double()


@dataclass
class Position:
    history: int
    mass: float
    x: torch.Tensor
    y: torch.Tensor
    defender_reach: torch.Tensor


class ExactOpening:
    def __init__(self, rows, d, truth, seat, prefix=0, batch=32):
        self.rows, self.d, self.t = rows, d.double(), truth.double()
        assert torch.equal(self.d, self.d.T), 'Match existing symmetric-game D1'
        self.seat, self.prefix, self.batch = seat, prefix, batch
        self.h, self.k = len(d), truth.shape[-1]
        self.win, self.terminal_mass = 0., 0.
        self.frontier, self.events = [], []
        self.nodes = self.d1_nodes = 0
        self.probes = []

    def safe(self, history):
        actor = history.bit_count()%2
        if history.bit_length() == self.k:return True
        if actor == self.seat:return self.rows.covers(history)
        if history.bit_count()//2 < self.prefix:return True
        return all(self.rows.covers(history | (1<<a)) for a in range(history.bit_length(),self.k))

    @torch.no_grad()
    def d1(self, histories, reaches):
        """Batched equivalent of StableBlockD1; group uses a common last claim."""
        last = histories[0].bit_length()-1
        assert all(h.bit_length()-1 == last for h in histories)
        b = len(histories)
        mass = self.d[None]*reaches[:,None,:]
        mass /= mass.sum(-1,keepdim=True).clamp_min(1e-300)
        q = self.d.new_full((b,self.h,self.k+1), -torch.inf)
        if last >= 0:q[:,:,0] = (mass*(1-self.t[:,:,last])).sum(-1)
        raises = list(range(last+1,self.k))
        if raises:
            hs = [h | (1<<a) for h in histories for a in raises]
            p = self.rows.rows(hs).double().reshape(b,len(raises),self.h,self.k+1)
            p /= p.sum(-1,keepdim=True)
            # Keep contractions and normalization in float64 to preserve D1 ties.
            payoff = torch.einsum('brya,xya->brxy',p[:,:,:,last+2:],1-self.t[:,:,last+1:])
            payoff += p[:,:,None,:,0]*self.t[:,:,raises].permute(2,0,1)[None]
            q[:,:,last+2:] = (payoff*mass[:,None]).sum(-1).transpose(1,2)
        q.clamp_max_(1.)
        choice = (q >= q.amax(-1,keepdim=True)-1e-12).to(torch.int8).argmax(-1)
        return torch.nn.functional.one_hot(choice,self.k+1).double(), q

    @torch.no_grad()
    def integrate(self, log=None, max_seconds=None, min_mass=0., max_ply=None):
        u = self.d.new_full((self.h,),1/self.h)
        pending = [Position(0,1.,u,u,u)]
        started = time.perf_counter()
        while pending:
            groups = defaultdict(list)
            for row in pending:
                if (not self.safe(row.history) or row.mass<min_mass or
                    max_ply is not None and row.history.bit_count()>=max_ply or
                    max_seconds is not None and time.perf_counter()-started > max_seconds):
                    self.frontier.append(row)
                else:
                    groups[(row.history.bit_count(),row.history.bit_length())].append(row)
            pending = []
            for (ply,length), group in sorted(groups.items()):
                for begin in range(0,len(group),self.batch):
                    chunk = group[begin:begin+self.batch]
                    if max_seconds is not None and time.perf_counter()-started > max_seconds:
                        self.frontier.extend(group[begin:])
                        break
                    hs = [r.history for r in chunk]
                    actor = ply%2
                    x,y,pred = [torch.stack([getattr(r,key) for r in chunk]) for key in ('x','y','defender_reach')]
                    if actor == self.seat:
                        p = self.rows.rows(hs)
                    elif length == self.k or ply//2 < self.prefix:
                        p = self.d.new_zeros(len(chunk),self.h,self.k+1)
                        p[:,:,0 if length==self.k else length+1] = 1
                    else:
                        p,_ = self.d1(hs,pred)
                        if len(self.probes)<12:
                            for i,h in enumerate(hs[:12-len(self.probes)]):
                                self.probes.append((h,pred[i].cpu().clone(),p[i].argmax(-1).cpu().clone()))
                        self.d1_nodes += len(chunk)
                    joint = self.d[None]*x[:,:,None]*y[:,None,:]
                    joint /= joint.sum((1,2),keepdim=True)
                    marginal = joint.sum(2 if actor==0 else 1)
                    action_mass = (p*marginal[:,:,None]).sum(1)
                    total = action_mass.sum(-1)
                    assert bool((total>0).all())
                    weights = self.d.new_tensor([r.mass for r in chunk])
                    if length:
                        winner = self.t[:,:,length-1] if actor==1 else 1-self.t[:,:,length-1]
                        if self.seat==1:winner=1-winner
                        cp = p[:,:,0]
                        calljoint = joint*(cp[:,:,None] if actor==0 else cp[:,None,:])
                        self.win += float((weights/total*(calljoint*winner).sum((1,2))).sum())
                        self.terminal_mass += float((weights*action_mass[:,0]/total).sum())
                    # This is the same global action normalization used by play().
                    # D1 separately uses per-hand normalized defender rows.
                    prob = action_mass/total[:,None]
                    bi,ai = torch.where(prob[:,1:]>0)
                    ai=ai+1
                    own = x if actor==0 else y
                    nxt = own[bi]*p[bi,:,ai]
                    nxt /= nxt.sum(-1,keepdim=True)
                    nr = pred[bi]
                    if actor==self.seat:
                        nr = nr*p[bi,:,ai]/p[bi].sum(-1)
                        nr /= nr.sum(-1,keepdim=True).clamp_min(1e-300)
                    xx = nxt if actor==0 else x[bi]
                    yy = y[bi] if actor==0 else nxt
                    mm = (weights[bi]*prob[bi,ai]).cpu().tolist()
                    for j,(i,a,m) in enumerate(zip(bi.cpu().tolist(),ai.cpu().tolist(),mm)):
                        pending.append(Position(hs[i] | (1<<(a-1)),m,xx[j],yy[j],nr[j]))
                    self.nodes += len(chunk)
            row = dict(ply=ply if groups else None,nodes=self.nodes,d1_nodes=self.d1_nodes,
                pending=len(pending),frontiers=len(self.frontier),terminal_mass=self.terminal_mass,
                terminal_win=self.win,seconds=time.perf_counter()-started)
            self.events.append(row)
            if log:log(row)
        tail = sum(r.mass for r in self.frontier)
        assert abs(self.terminal_mass+tail-1) < 2e-9, (self.terminal_mass,tail)
        return dict(win_contribution=self.win,terminal_mass=self.terminal_mass,tail_mass=tail,
            bounds=[self.win,self.win+tail],frontiers=len(self.frontier),nodes=self.nodes,
            d1_nodes=self.d1_nodes,seconds=time.perf_counter()-started)


def residual_scores(records, boundary):
    """Reuse only raw outcomes whose path hit the exact frontier; no old controls.

    Their old action controls include already-integrated opening actions and
    must not be reused as suffix corrections.
    """
    values=[]
    for row in records:
        history=0
        for action in row['actions']:
            if history in boundary:
                values.append(row['score']);break
            if action==0:break
            history |= 1<<(action-1)
    return values


@torch.no_grad()
def frontier_baselines(frontier, d, truth, matrix, defender):
    """Cheap fixed public-PBS baselines; integrate their full frontier mean."""
    result = d.new_empty(len(frontier),2,dtype=torch.float64)
    groups=defaultdict(list)
    for i,r in enumerate(frontier):
        groups[(r.history.bit_length()-1,r.history.bit_count()%2)].append(i)
    d=d.double();truth=truth.double();matrix=matrix.double()
    for (last,actor), ids in groups.items():
        for start in range(0,len(ids),4096):
            ii=ids[start:start+4096]
            own=torch.stack([frontier[i].x if actor==0 else frontier[i].y for i in ii])
            opp=torch.stack([frontier[i].y if actor==0 else frontier[i].x for i in ii])
            mass=opp@d.T
            call=opp@(d*(1-2*truth[:,:,last])).T
            continuation=opp@(d*matrix[last]).T
            z=(own*mass).sum(-1)
            values=torch.stack(((own*call).sum(-1)/z,
                                (own*torch.maximum(call,continuation)).sum(-1)/z),-1)
            result[ii]=.5+.5*values*(1 if actor==defender else -1)
    return result
