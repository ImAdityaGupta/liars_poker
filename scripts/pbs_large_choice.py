"""Bounded frontier contractions and fused public-tree CFR operations.

The game, alternating update order, float32 state, linear own-reach averaging,
and roundoff floor are unchanged. CUDA kernels avoid edge-sized intermediates;
CPU uses the reference implementations for portability and verification.
"""
import time
import torch
from scripts.pbs_sog_committed import MemoryChoiceEngine

try:
    import triton as tr
    import triton.language as tl
except ImportError:
    tr = None

if tr is not None:
    @tr.jit
    def _choice_input(Rown,Rother,Reg,Sum,Ids,Boundary,W,Out,
                      L,N,H:tl.constexpr,ROWS,ACTOR:tl.constexpr,
                      AVERAGE:tl.constexpr,BLOCK:tl.constexpr):
        i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);ok=i<ROWS*H
        row=i//H;h=i%H;idx=tl.load(Ids+row,ok,0)
        node=tl.load(Boundary+idx%L,ok,0);b=idx//L
        off=(b*N+node)*H+h
        own=tl.load(Rown+off,ok,0)
        r0=tl.load(Reg+idx*2*H+h,ok,0);r1=tl.load(Reg+idx*2*H+H+h,ok,0)
        mass=r0+r1;p0=tl.where(mass>0,r0/tl.maximum(mass,1e-30),.5)
        p1=tl.where(mass>0,r1/tl.maximum(mass,1e-30),.5)
        if AVERAGE:
            weight=tl.load(W)+1
            s0=tl.load(Sum+idx*2*H+h,ok,0);s1=tl.load(Sum+idx*2*H+H+h,ok,0)
            tl.store(Sum+idx*2*H+h,s0+(weight*own)*p0,ok)
            tl.store(Sum+idx*2*H+H+h,s1+(weight*own)*p1,ok)
        if ACTOR:
            tl.store(Out+i,tl.load(Rother+off,ok,0),ok)
        else:
            tl.store(Out+row*2*H+h,own*p0,ok)
            tl.store(Out+row*2*H+H+h,own*p1,ok)

    @tr.jit
    def _choice_output(Q,Reg,Ids,Boundary,V,L,N,H:tl.constexpr,ROWS,
                       ACTOR:tl.constexpr,EPS:tl.constexpr,BLOCK:tl.constexpr):
        i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);ok=i<ROWS*H
        row=i//H;h=i%H;idx=tl.load(Ids+row,ok,0)
        node=tl.load(Boundary+idx%L,ok,0);b=idx//L
        if ACTOR:
            qc=tl.load(Q+row*2*H+h,ok,0);qm=tl.load(Q+row*2*H+H+h,ok,0)
            r0=tl.load(Reg+idx*2*H+h,ok,0);r1=tl.load(Reg+idx*2*H+H+h,ok,0)
            mass=r0+r1;p0=tl.where(mass>0,r0/tl.maximum(mass,1e-30),.5)
            p1=tl.where(mass>0,r1/tl.maximum(mass,1e-30),.5)
            value=qc*p0+qm*p1
            delta=qm-qc;mean=delta*p1;a0=-mean;a1=delta-mean
            floor=8*EPS*tl.maximum(tl.abs(qc),tl.abs(qm))
            a0=tl.where(tl.abs(a0)>floor,a0,0.);a1=tl.where(tl.abs(a1)>floor,a1,0.)
            tl.store(Reg+idx*2*H+h,tl.maximum(r0+a0,0.),ok)
            tl.store(Reg+idx*2*H+H+h,tl.maximum(r1+a1,0.),ok)
        else:value=-tl.load(Q+i,ok,0)
        tl.store(V+(b*N+node)*H+h,value,ok)

    @tr.jit
    def _matmul(A,B,C,M,N:tl.constexpr,K:tl.constexpr,
                AM:tl.constexpr,AK:tl.constexpr,BK:tl.constexpr,BN:tl.constexpr,
                BM:tl.constexpr=32,B_N:tl.constexpr=64,B_K:tl.constexpr=32):
        m=tl.program_id(0)*BM+tl.arange(0,BM)
        n=tl.program_id(1)*B_N+tl.arange(0,B_N)
        kk=tl.arange(0,B_K)
        acc=tl.full((BM,B_N),0,tl.float32)
        for start in range(tr.cdiv(K,B_K)):
            k=start*B_K+kk
            a=tl.load(A+m[:,None]*AM+k[None,:]*AK,(m[:,None]<M)&(k[None,:]<K),0)
            b=tl.load(B+k[:,None]*BK+n[None,:]*BN,(k[:,None]<K)&(n[None,:]<N),0)
            acc+=tl.dot(a,b,input_precision='tf32x3')
        tl.store(C+m[:,None]*N+n[None,:],acc,(m[:,None]<M)&(n[None,:]<N))

    @tr.jit
    def _reach(R, P, Parent, Child, Local, E, N,
               PE, H:tl.constexpr, OWN:tl.constexpr, SIZE,
               BLOCK:tl.constexpr):
        i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK); ok=i<SIZE
        h=i%H; e=i//H%E; b=i//(H*E)
        parent=tl.load(Parent+e,ok,0); child=tl.load(Child+e,ok,0)
        v=tl.load(R+(b*N+parent)*H+h,ok,0)
        if OWN:
            local=tl.load(Local+e,ok,0)
            v*=tl.load(P+(b*PE+local)*H+h,ok,0)
        tl.store(R+(b*N+child)*H+h,v,ok)

    @tr.jit
    def _average(S,P,R,Parents,G,W,E,N,H:tl.constexpr,
                 GADGET:tl.constexpr,SIZE,BLOCK:tl.constexpr):
        i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK); ok=i<SIZE
        h=i%H;e=i//H%E;b=i//(H*E);pa=tl.load(Parents+e,ok,0)
        v=tl.load(W)+1
        v=v*tl.load(R+(b*N+pa)*H+h,ok,0)*tl.load(P+i,ok,0)
        if GADGET:v*=tl.load(G+(b*2+1)*H+h,ok,0)
        tl.store(S+i,tl.load(S+i,ok,0)+v,ok)

    @tr.jit
    def _normalize(Z,Out,Starts,Degrees,E,H:tl.constexpr,
                   GROUPS,A:tl.constexpr,BH:tl.constexpr):
        g=tl.program_id(0);b=tl.program_id(1);h=tl.program_id(2)*BH+tl.arange(0,BH)
        a=tl.arange(0,A);first=tl.load(Starts+g);n=tl.load(Degrees+g)
        off=(b*E+first+a[:,None])*H+h[None,:]
        valid=(a[:,None]<n)&(h[None,:]<H)
        z=tl.load(Z+off,valid,0);mass=tl.sum(z,0)
        p=tl.where(mass[None,:]>0,z/tl.maximum(mass[None,:],1.17549435e-38),1./n)
        tl.store(Out+off,p,valid)

    @tr.jit
    def _regret(Q,Reg,P,Starts,Degrees,E,H:tl.constexpr,
                A:tl.constexpr,BH:tl.constexpr,EPS:tl.constexpr):
        g=tl.program_id(0);b=tl.program_id(1);h=tl.program_id(2)*BH+tl.arange(0,BH)
        a=tl.arange(0,A);first=tl.load(Starts+g);n=tl.load(Degrees+g)
        off=(b*E+first+a[:,None])*H+h[None,:]
        valid=(a[:,None]<n)&(h[None,:]<H)
        q=tl.load(Q+off,valid,0);p=tl.load(P+off,valid,0)
        anchor=tl.load(Q+(b*E+first)*H+h,h<H,0)
        delta=q-anchor[None,:]
        mean=tl.sum(tl.where(valid,delta*p,0.),0)/tl.maximum(tl.sum(p,0),1.17549435e-38)
        advantage=delta-mean[None,:]
        scale=tl.max(tl.abs(q),0)
        advantage=tl.where(tl.abs(advantage)>8*EPS*scale[None,:],advantage,0.)
        reg=tl.maximum(tl.load(Reg+off,valid,0)+advantage,0.)
        reg=tl.where(valid,reg,0.)
        mass=tl.sum(reg,0)
        prob=tl.where(mass[None,:]>0,reg/tl.maximum(mass[None,:],1.17549435e-38),1./n)
        tl.store(Reg+off,reg,valid);tl.store(P+off,prob,valid)

    @tr.jit
    def _backup_single(V,Q,Call,Nodes,CallRows,Offsets,Local,N,E,GN,G,H:tl.constexpr,
                       WRITEQ:tl.constexpr,SIZE,BLOCK:tl.constexpr):
        i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);ok=i<SIZE
        h=i%H;g=i//H%G;b=i//(H*G)
        node=tl.load(Nodes+g,ok,0);row=tl.load(CallRows+g,ok,0)
        value=tl.load(Call+(b*GN+row)*H+h,ok,0)
        tl.store(V+(b*N+node)*H+h,value,ok)
        if WRITEQ:
            first=tl.load(Offsets+node,ok,0);local=tl.load(Local+first,ok,0)
            tl.store(Q+(b*E+local)*H+h,value,ok)

    @tr.jit
    def _backup(V,Q,P,Reg,Call,Nodes,CallRows,Offsets,Degrees,Child,Local,
                N,E,GN,H:tl.constexpr,
                OWN:tl.constexpr,UPDATE:tl.constexpr,BR:tl.constexpr,WRITEQ:tl.constexpr,
                A:tl.constexpr,BH:tl.constexpr,EPS:tl.constexpr):
        g=tl.program_id(0);b=tl.program_id(1);h=tl.program_id(2)*BH+tl.arange(0,BH)
        a=tl.arange(0,A);node=tl.load(Nodes+g)
        first=tl.load(Offsets+node);degree=tl.load(Degrees+node)
        local=tl.load(Local+first)
        child=tl.load(Child+first+a,a<degree,-1)
        valid=(a[:,None]<degree)&(h[None,:]<H)
        callrow=tl.load(CallRows+g)
        vc=tl.load(Call+(b*GN+callrow)*H+h,h<H,0)
        qr=tl.load(V+(b*N+tl.maximum(child[:,None],0))*H+h[None,:],valid&(child[:,None]>=0),0)
        q=tl.where(child[:,None]<0,vc[None,:],qr)
        q=tl.where(valid,q,0.)
        off=(b*E+local+a[:,None])*H+h[None,:]
        if OWN:
            p=tl.load(P+off,valid,0)
            if BR:value=tl.max(tl.where(valid,q,-float('inf')),0)
            else:value=tl.sum(q*p,0)
            if UPDATE:
                anchor=tl.sum(tl.where(a[:,None]==0,q,0.),0)
                delta=q-anchor[None,:]
                mean=tl.sum(tl.where(valid,delta*p,0.),0)/tl.maximum(tl.sum(p,0),1.17549435e-38)
                advantage=delta-mean[None,:];scale=tl.max(tl.abs(q),0)
                advantage=tl.where(tl.abs(advantage)>8*EPS*scale[None,:],advantage,0.)
                reg=tl.maximum(tl.load(Reg+off,valid,0)+advantage,0.)
                reg=tl.where(valid,reg,0.);mass=tl.sum(reg,0)
                prob=tl.where(mass[None,:]>0,reg/tl.maximum(mass[None,:],1.17549435e-38),1./degree)
                tl.store(Reg+off,reg,valid);tl.store(P+off,prob,valid)
            elif WRITEQ:tl.store(Q+off,q,valid)
        else:value=tl.sum(q,0)
        tl.store(V+(b*N+node)*H+h,value,h<H)


class LargeChoiceEngine(MemoryChoiceEngine):
    """Drop-in reference-compatible engine with bounded temporary storage."""
    leaf_rows=16384
    hand_tile=32
    tensor_matmul=False
    packed_payoffs=False
    fused_frontier=True
    degree_buckets=True

    def mm(self,a,b):
        if not (self.fused and self.tensor_matmul):return a@b
        shape=a.shape;aa=a.reshape(-1,shape[-1]);out=a.new_empty(len(aa),b.shape[1])
        if len(aa):
            _matmul[(tr.cdiv(len(aa),32),tr.cdiv(b.shape[1],64))](
                aa,b,out,len(aa),b.shape[1],b.shape[0],aa.stride(0),aa.stride(1),
                b.stride(0),b.stride(1),num_warps=4,num_stages=2)
        return out.reshape(*shape[:-1],b.shape[1])

    @property
    def choice_p(self):
        if getattr(self,'_choice_p',None) is not None:return self._choice_p
        if getattr(self,'choice_reg',None) is None:return None
        # Compatibility access for inspection/tests only. The update hot path
        # normalizes bounded chunks and never materializes this full tensor.
        mass=self.choice_reg.sum(1,keepdim=True)
        return torch.where(mass>0,self.choice_reg/mass.clamp_min(1e-30),.5)

    @choice_p.setter
    def choice_p(self,value):self._choice_p=value

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.fused=tr is not None and self.d.is_cuda and self.d.dtype==torch.float32
        if self.fused:self._choice_p=None
        self.groups=[];self.level_maps=[];self.backup_maps=[]
        self.inline_regret=True
        self.workspace=None
        self.leaf_workspace=None
        for s in (0,1):
            nodes=self.tree.decision_nodes[s]
            starts=self.tree.local[self.tree.offsets[nodes]]
            degrees=self.tree.degrees[nodes]
            self.groups.append((starts,degrees,int(degrees.max()) if len(degrees) else 1))
        for level in self.tree.levels:
            rr=level['raises']
            self.level_maps.append((self.tree.parent[rr],self.tree.child[rr],level['raise_local']))
            nodes=level['active_nodes'];parts=[]
            for claim,edges in level['calls']:
                parents=self.tree.parent[edges]
                parts.append((claim,parents,torch.searchsorted(nodes,parents),self.tree.local[edges]))
            degrees=self.tree.degrees[nodes]
            degree=int(degrees.max()) if len(nodes) else 1
            buckets=[];limit=1;max_width=1<<(degree-1).bit_length()
            while limit<=max_width:
                indices=torch.where((degrees<=limit)&(degrees>(limit//2)))[0]
                if len(indices):buckets.append((nodes[indices],indices,limit))
                limit*=2
            self.backup_maps.append((nodes,parts,degree,buckets,torch.arange(len(nodes),device=self.d.device)))
        # Explicit matrix leaves never use the neural leaf service inherited
        # from SOGEngine. Releasing it avoids duplicate grouped payoff storage.
        self.leaf=None
        self.packed_groups=[(torch.cat((exact.T,learned.T),1).contiguous(),
                             torch.cat((exact,learned),0).contiguous())
                            for _,exact,learned in self.choice_leaf.groups]

    def reaches(self,p,x,y):
        if not self.fused:return super().reaches(p,x,y)
        tree=self.tree
        if self.updating:
            self._workspace()
            r=list(self.workspace[:2])
        else:r=[x.new_empty(len(x),tree.n,x.shape[-1]),y.new_empty(len(y),tree.n,y.shape[-1])]
        r[0][:,0]=x;r[1][:,0]=y
        for level,(parent,child,local) in zip(tree.levels,self.level_maps):
            if not len(parent):continue
            for seat in (0,1):
                h=self.hands[seat];size=self.batch*len(parent)*h
                _reach[(tr.cdiv(size,256),)](r[seat],p[seat],parent,child,local,
                    len(parent),tree.n,p[seat].shape[1],h,seat==level['actor'],size,256,
                    enable_fp_fusion=False)
        return r

    def _workspace(self):
        if self.workspace is None:
            self.workspace=[self.d.new_empty(self.batch,self.tree.n,len(self.d)) for _ in range(3)]
        return self.workspace

    def close(self):
        super().close()
        self.workspace=None
        self.leaf_workspace=None

    def prepare_graph(self,x,y):
        if not self.fused:return super().prepare_graph(x,y)
        if self.graphs or not self.graph_requested:return
        began=time.perf_counter();self.reset(x,y);self._workspace()
        # The legacy graph warmup leaves both current- and side-stream free
        # lists resident. At three million edges those unused blocks prevent
        # the graph's private pool from obtaining contiguous workspace.
        torch.cuda.synchronize();torch.cuda.empty_cache()
        stream=torch.cuda.Stream(device=self.d.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):self.step()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize();torch.cuda.empty_cache()
        self.reset(x,y);graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):self.step()
        self.graphs[True]=graph
        self.reset(x,y);self.graph_seconds=time.perf_counter()-began

    def normalize(self,z,seat,*,out=None):
        if not getattr(self,'fused',False):
            result=super().normalize(z,seat)
            if out is not None:out.copy_(result);return out
            return result
        if out is None:out=torch.empty_like(z)
        starts,degrees,degree=self.groups[seat]
        if len(starts):
            _normalize[(len(starts),len(z),tr.cdiv(z.shape[-1],self.hand_tile))](
                z,out,starts,degrees,z.shape[1],z.shape[2],len(starts),
                tr.next_power_of_2(degree),self.hand_tile,enable_fp_fusion=False)
        return out

    def update_choice_policy(self):
        if getattr(self,'fused',False):return
        return super().update_choice_policy()

    def reset(self,x,y):
        if not getattr(self,'fused',False):return super().reset(x,y)
        from scripts.pbs_sog import SOGEngine
        SOGEngine.reset(self,x,y)
        self.choice_reg.zero_();self.choice_sum.zero_()

    def leaves(self,reaches,seat,*,initial_values=None,best_response=False):
        """Never materialize both full frontier reaches or full two-action Q."""
        if not len(self.tree.boundary):return None
        if self.fused and self.fused_frontier and self.updating and initial_values is not None:
            self._leaves_fused(reaches,seat,initial_values)
            return None
        h=len(self.d);count=len(self.tree.boundary)
        value=self.d.new_empty(self.batch*count,h) if initial_values is None else initial_values
        probability=None if (best_response or self.updating and self.fused) else (self.choice_p if self.updating else self.choice_average())
        for group,(ids,exact,learned) in enumerate(self.choice_leaf.groups):
            for begin in range(0,len(ids),self.leaf_rows):
                ii=ids[begin:begin+self.leaf_rows]
                nodes=self.tree.boundary[ii%count];batch=ii//count
                rx=reaches[0][batch,nodes];ry=reaches[1][batch,nodes]
                own,opponent=(rx,ry) if self.tree.actor==0 else (ry,rx)
                if best_response:p=None
                elif probability is None:
                    reg=self.choice_reg[ii];mass=reg.sum(1,keepdim=True)
                    p=torch.where(mass>0,reg/mass.clamp_min(1e-30),.5)
                else:p=probability[ii]
                if self.updating and seat==0:
                    self.choice_sum[ii]=self.choice_sum[ii]+(self.counter+1)*own[:,None]*p
                if seat==self.tree.actor:
                    if self.packed_payoffs:
                        both=self.mm(opponent,self.packed_groups[group][0]);qc,qm=both.split(h,-1)
                    else:qc=self.mm(opponent,exact.T);qm=self.mm(opponent,learned.T)
                    out=torch.maximum(qc,qm) if best_response else qc*p[:,0]+qm*p[:,1]
                    if self.updating:
                        # Same anchor-subtracted two-action CFR+ update.
                        delta=qm-qc;mean=delta*p[:,1]
                        a=torch.stack((-mean,delta-mean),1)
                        scale=torch.maximum(qc.abs(),qm.abs())[:,None]
                        a=torch.where(a.abs()>8*torch.finfo(value.dtype).eps*scale,a,0.)
                        reg=(self.choice_reg[ii]+a).clamp_min_(0)
                        self.choice_reg[ii]=reg
                        mass=reg.sum(1,keepdim=True)
                        if not self.fused:self.choice_p[ii]=torch.where(mass>0,reg/mass.clamp_min(1e-30),.5)
                else:
                    if self.packed_payoffs:
                        weighted=torch.cat((own*p[:,0],own*p[:,1]),-1)
                        out=-self.mm(weighted,self.packed_groups[group][1])
                    else:out=-self.mm(own*p[:,0],exact)-self.mm(own*p[:,1],learned)
                if initial_values is None:value[ii]=out
                else:value[batch,nodes]=out
        return value.reshape(self.batch,count,h) if initial_values is None else None

    def _leaves_fused(self,reaches,seat,value):
        h=len(self.d);count=len(self.tree.boundary);actor=self.tree.actor
        if self.leaf_workspace is None:
            rows=min(self.leaf_rows,max(len(ids) for ids,_,_ in self.choice_leaf.groups))
            self.leaf_workspace=[self.d.new_empty(rows*2*h) for _ in range(2)]
        for group,(ids,_,_) in enumerate(self.choice_leaf.groups):
            for begin in range(0,len(ids),self.leaf_rows):
                ii=ids[begin:begin+self.leaf_rows];n=len(ii)
                width=h if seat==actor else 2*h;outwidth=2*h if seat==actor else h
                inputs=self.leaf_workspace[0][:n*width].view(n,width)
                q=self.leaf_workspace[1][:n*outwidth].view(n,outwidth)
                _choice_input[(tr.cdiv(n*h,256),)](
                    reaches[actor],reaches[1-actor],self.choice_reg,self.choice_sum,
                    ii,self.tree.boundary,self.counter,inputs,count,self.tree.n,h,n,
                    seat==actor,seat==0,256,enable_fp_fusion=False)
                matrix=self.packed_groups[group][0 if seat==actor else 1]
                if self.tensor_matmul:q.copy_(self.mm(inputs,matrix))
                else:torch.mm(inputs,matrix,out=q)
                _choice_output[(tr.cdiv(n*h,256),)](
                    q,self.choice_reg,ii,self.tree.boundary,value,count,self.tree.n,h,n,
                    seat==actor,torch.finfo(self.d.dtype).eps,256,enable_fp_fusion=False)

    def _accumulate(self,reaches,weight):
        for seat in (0,1):
            p=self.p[seat];size=p.numel()
            if size:
                _average[(tr.cdiv(size,256),)](self.sums[seat],p,reaches[seat],
                    self.tree.parents[seat],self.gadget_p,self.counter,p.shape[1],self.tree.n,
                    p.shape[2],self.protected is not None and seat!=self.protected,size,256,
                    enable_fp_fusion=False)
        self.gadget_sum.add_(weight*self.gadget_p)

    def backup(self,p,reaches,seat,leaves,best_response=False,*,initial_values=None,return_q=True):
        if not self.fused:return super().backup(p,reaches,seat,leaves,best_response,initial_values=initial_values)
        tree=self.tree;h=self.hands[seat]
        v=self.d.new_empty(self.batch,tree.n,h) if initial_values is None else initial_values
        update=self.updating and self.inline_regret and not best_response
        own_q=None if update or not return_q else torch.empty_like(p[seat])
        if len(tree.boundary) and leaves is not None:v[:,tree.boundary]=leaves
        for level,(nodes,parts,degree,buckets,all_rows) in reversed(list(zip(tree.levels,self.backup_maps))):
            if not len(nodes):continue
            actor=level['actor']
            call=self.d.new_zeros(self.batch,len(nodes),h)
            for claim,parents,ids,local in parts:
                factor=reaches[1-seat][:,parents]
                if actor!=seat:factor=factor*p[actor][:,local]
                payoff=self.u[claim]*(1 if actor==1 else -1)
                call[:,ids]=self.mm(factor,payoff.T) if seat==0 else -self.mm(factor,payoff)
            dummy=p[actor]
            for subset,call_rows,width in buckets if self.degree_buckets else [(nodes,all_rows,tr.next_power_of_2(degree))]:
                if width==1 and not (tree.last<0 and tree.k==1):
                    size=self.batch*len(subset)*h
                    _backup_single[(tr.cdiv(size,256),)](
                        v,own_q if own_q is not None else dummy,call,subset,call_rows,
                        tree.offsets,tree.local,tree.n,p[actor].shape[1],len(nodes),len(subset),h,
                        actor==seat and own_q is not None,size,256,enable_fp_fusion=False)
                    continue
                _backup[(len(subset),self.batch,tr.cdiv(h,self.hand_tile))](
                    v,own_q if own_q is not None else dummy,p[actor],
                    self.reg[seat] if update else dummy,call,subset,call_rows,tree.offsets,
                    tree.degrees,tree.child,tree.local,tree.n,p[actor].shape[1],len(nodes),h,
                    actor==seat,update and actor==seat,best_response,own_q is not None,
                    width,self.hand_tile,torch.finfo(self.d.dtype).eps,
                    enable_fp_fusion=False)
        return v,own_q

    def step(self,observer=None):
        if not self.fused:return super().step(observer)
        if observer is not None:raise NotImplementedError('Use saved average policies for this engine')
        self.updating=True
        try:
            weight=self.counter+1
            for seat in (0,1):
                roots=self.entered();reaches=self.reaches(self.p,*self.ones)
                if seat==0:self._accumulate(reaches,weight)
                for s in (0,1):reaches[s].mul_(roots[s][:,None])
                initial=self._workspace()[2]
                leaves=self.leaves(reaches,seat,initial_values=initial)
                values,q=self.backup(self.p,reaches,seat,leaves,initial_values=initial)
                del initial
                del reaches,leaves
                self.value_sum[seat].add_(weight*values[:,0])
                if self.protected is not None and seat!=self.protected:
                    compat=self.base[self.protected]@(self.d if self.protected==0 else self.d.T)
                    gq=torch.stack((self.optout*compat,values[:,0]),1)
                    gd=gq-gq[:,:1]
                    ga=gd-(gd*self.gadget_p).sum(1,keepdim=True)/self.gadget_p.sum(1,keepdim=True)
                    ga=torch.where(ga.abs()>8*torch.finfo(gq.dtype).eps*gq.abs().amax(1,keepdim=True),ga,0.)
                    self.gadget_reg.add_(ga).clamp_min_(0)
                    mass=self.gadget_reg.sum(1,keepdim=True)
                    self.gadget_p.copy_(torch.where(mass>0,self.gadget_reg/mass.clamp_min(1e-30),.5))
                del values
                starts,degrees,degree=self.groups[seat]
                if len(starts) and q is not None:
                    _regret[(len(starts),self.batch,tr.cdiv(self.hands[seat],self.hand_tile))](
                        q,self.reg[seat],self.p[seat],starts,degrees,q.shape[1],q.shape[2],
                        tr.next_power_of_2(degree),self.hand_tile,torch.finfo(q.dtype).eps,
                        enable_fp_fusion=False)
                del q
            self.counter.add_(1)
        finally:self.updating=False
