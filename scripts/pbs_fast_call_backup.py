"""Exact direct gathers/scatters for known-unique public CALL rows.

Avoid deterministic index_put sorting. Keep the original cuBLAS shapes,
payoff signs, CFR reduction kernels and update order.
"""
from types import MethodType
import torch
import triton as tr
import triton.language as tl
from scripts.pbs_large_choice import _backup,_backup_single


@tr.jit
def _factor(R,P,Parents,Local,Out,COUNT,N,E,H:tl.constexpr,SIZE,OPPONENT:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);ok=i<SIZE;hand=i%H;row=i//H%COUNT;batch=i//(H*COUNT)
    parent=tl.load(Parents+row,ok,0);value=tl.load(R+(batch*N+parent)*H+hand,ok,0.)
    if OPPONENT:
        action=tl.load(Local+row,ok,0);value=value*tl.load(P+(batch*E+action)*H+hand,ok,0.)
    tl.store(Out+i,value,ok)


@tr.jit
def _call_scatter(Q,Out,Ids,COUNT,N,H:tl.constexpr,SIZE,NEGATE:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);ok=i<SIZE;hand=i%H;row=i//H%COUNT;batch=i//(H*COUNT)
    node=tl.load(Ids+row,ok,0);value=tl.load(Q+i,ok,0.)
    if NEGATE:value=-value
    tl.store(Out+(batch*N+node)*H+hand,value,ok)


def backup(self,p,reaches,seat,leaves,best_response=False,*,initial_values=None,return_q=True):
    tree=self.tree;h=self.hands[seat]
    v=self.d.new_empty(self.batch,tree.n,h) if initial_values is None else initial_values
    update=self.updating and self.inline_regret and not best_response
    own_q=None if update or not return_q else torch.empty_like(p[seat])
    if len(tree.boundary) and leaves is not None:v[:,tree.boundary]=leaves
    for level,(nodes,parts,degree,buckets,all_rows) in reversed(list(zip(tree.levels,self.backup_maps))):
        if not len(nodes):continue
        actor=level['actor'];call=self.d.new_zeros(self.batch,len(nodes),h)
        for claim,parents,ids,local in parts:
            factor=self.d.new_empty(self.batch,len(parents),h);size=factor.numel()
            _factor[(tr.cdiv(size,256),)](reaches[1-seat],p[actor],parents,local,factor,
                len(parents),tree.n,p[actor].shape[1],h,size,actor!=seat,256,enable_fp_fusion=False)
            payoff=self._fast_call_payoffs[actor][claim]
            q=self.mm(factor,payoff.T) if seat==0 else self.mm(factor,payoff)
            _call_scatter[(tr.cdiv(size,256),)](q,call,ids,len(parents),len(nodes),h,size,seat==1,256,enable_fp_fusion=False)
        dummy=p[actor]
        for subset,call_rows,width in buckets if self.degree_buckets else [(nodes,all_rows,tr.next_power_of_2(degree))]:
            if width==1 and not (tree.last<0 and tree.k==1):
                size=self.batch*len(subset)*h
                _backup_single[(tr.cdiv(size,256),)](v,own_q if own_q is not None else dummy,call,subset,call_rows,
                    tree.offsets,tree.local,tree.n,p[actor].shape[1],len(nodes),len(subset),h,
                    actor==seat and own_q is not None,size,256,enable_fp_fusion=False)
                continue
            _backup[(len(subset),self.batch,tr.cdiv(h,self.hand_tile))](v,
                own_q if own_q is not None else dummy,p[actor],self.reg[seat] if update else dummy,call,
                subset,call_rows,tree.offsets,tree.degrees,tree.child,tree.local,tree.n,p[actor].shape[1],
                len(nodes),h,actor==seat,update and actor==seat,best_response,own_q is not None,
                width,self.hand_tile,torch.finfo(self.d.dtype).eps,enable_fp_fusion=False)
    return v,own_q


def enable(engine):
    if getattr(engine,'fast_call_backup',False):return
    engine._original_backup=engine.backup
    if not hasattr(engine.arena,'fast_call_payoffs'):
        engine.arena.fast_call_payoffs=tuple(tuple(engine.u[c]*sign for c in range(len(engine.u))) for sign in (-1,1))
    engine._fast_call_payoffs=engine.arena.fast_call_payoffs
    engine.backup=MethodType(backup,engine);engine.fast_call_backup=True


def disable(engine):
    if not getattr(engine,'fast_call_backup',False):return
    engine.backup=engine._original_backup;engine.fast_call_backup=False
    del engine._fast_call_payoffs
