"""Inference adapter for audited feature models; keeps the existing play contract."""
from functools import partial
import torch
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs18_core import normalize
from scripts.pbs_leaf_refresh import RefreshEngine,RefreshSearch
from scripts.pbs_pipeline_research import ResearchValue
from scripts.pbs55_query_learning import QueryEngine


class ResearchRefreshEngine(RefreshEngine):
    def __init__(self,tree,net,batch,values=True,graph=True,refresh=4,call_layout='padded',mass_layout='dense'):
        if not isinstance(net,ResearchValue):raise TypeError('Research feature model required')
        n=tree.remaining
        row=torch.arange(n,device=tree.device)[:,None];col=torch.arange(n,device=tree.device)[None,:]
        i,j=torch.where((col>row)&(col<n-1))
        last=(j+tree.last+1).expand(batch,-1).reshape(-1)
        # Matmul per distinct public claim: never materialize [leaves,H,H].
        self.call_groups=[((last==claim).nonzero().flatten(),net.call_payoff[claim])
                          for claim in range(tree.last+2,tree.k-1)] if net.variant in ('call','all') else []
        self.call_layout=call_layout
        self.mass_layout=mass_layout
        if self.call_groups:
            nc=n-2;self.call_shape=(nc,batch*nc,tree.h)
            self.call_positions=((j-1)[None]*(batch*nc)+torch.arange(batch,device=tree.device)[:,None]*nc+i[None]).reshape(-1)
            self.call_matrices=net.call_payoff[tree.last+2:tree.k-1]
        super().__init__(tree,net,batch,values,graph,refresh)

    def leaf_values(self,ranges,need):
        net=self.net;raw_x,raw_y=ranges
        x,y=valid_range(raw_x),valid_range(raw_y)
        sx,sy=raw_x.sum(-1,keepdim=True),raw_y.sum(-1,keepdim=True)
        if self.a==1:x,y,sx,sy=y,x,sy,sx
        mass0=y@net.deal.T
        if self.mass_layout=='siblings':
            # First-action reach is identical across all later replies. Compute
            # its blocker contribution once, then gather it for each leaf.
            own=self.x if self.a==0 else self.y
            first=valid_range(own[:,None]*self.p0[:,1:])
            mass1=(first@net.deal)[:,self.ni].reshape(-1,self.h)
        elif self.mass_layout=='dense':mass1=x@net.deal
        else:raise ValueError(self.mass_layout)
        m0,m1=normalize(x*mass0),normalize(y*mass1)
        slot=0 if need is None else need
        if self.refresh_now:
            if self.call_groups:
                parts=[torch.nn.functional.one_hot(self.leaf_last+1,net.k+1).to(x.dtype),
                       x,y,m0@net.hand_summary,m1@net.hand_summary]
                if net.variant=='all':parts.extend((x.sqrt(),y.sqrt(),m0,m1))
                if self.call_layout=='padded':
                    px,py=x.new_zeros(self.call_shape),y.new_zeros(self.call_shape)
                    px.reshape(-1,self.h)[self.call_positions]=x
                    py.reshape(-1,self.h)[self.call_positions]=y
                    c0=(py@self.call_matrices.transpose(1,2)).reshape(-1,self.h)[self.call_positions]/mass0.clamp_min(1e-30)
                    c1=-(px@self.call_matrices).reshape(-1,self.h)[self.call_positions]/mass1.clamp_min(1e-30)
                elif self.call_layout=='grouped':
                    c0,c1=torch.empty_like(x),torch.empty_like(y)
                    for ids,u in self.call_groups:
                        c0[ids]=(y[ids]@u.T)/mass0[ids].clamp_min(1e-30)
                        c1[ids]=-(x[ids]@u)/mass1[ids].clamp_min(1e-30)
                else:raise ValueError(self.call_layout)
                parts.extend((c0,c1));f=torch.cat(parts,1)
            else:f=net.canonical_features(self.leaf_last,x,y,m0,m1)
            self.raw_cache[slot].copy_(net.raw_from_features(f))
        v0,v1=net.project(self.raw_cache[slot],m0,m1)
        result=v0*(mass0*sy),v1*(mass1*sx)
        return result if self.a==0 else result[::-1]


class ResearchSearch(RefreshSearch):
    def __init__(self,*args,refresh=4,call_layout='padded',mass_layout='dense',**kw):
        super().__init__(*args,refresh=refresh,**kw)
        self.engine_type=partial(ResearchRefreshEngine,refresh=refresh,call_layout=call_layout,mass_layout=mass_layout)


class ResearchQueryEngine(QueryEngine,ResearchRefreshEngine):
    """Existing RNG-isolated query capture, with the audited feature path."""
    pass


class ResearchQuerySearch(ResearchSearch):
    def __init__(self,*args,capture,refresh=4,**kw):
        super().__init__(*args,refresh=refresh,**kw);self.capture=capture
        self.engine_type=partial(ResearchQueryEngine,refresh=refresh,capture=capture)


def load_research_model(path,d,t,c):
    state=torch.load(path,map_location=d.device,weights_only=False)
    net=ResearchValue(d,t,c,state['variant'],width=state.get('width',512),head=state['head']).to(d.device).eval()
    net.load_state_dict(state['model']);return net,state
