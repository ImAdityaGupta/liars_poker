"""Measure exact-zero counterfactual support; never prune or change updates."""
import torch
import triton as tr
import triton.language as tl


@tr.jit
def _count(R,Nodes,Out,N,L,ROWS,H:tl.constexpr,BH:tl.constexpr):
    group=tl.program_id(0);row=group*16+tl.arange(0,16)
    node=tl.load(Nodes+row%L,row<ROWS,0);batch=row//L
    h=tl.arange(0,BH)
    x=tl.load(R+(batch[:,None]*N+node[:,None])*H+h[None,:],(row[:,None]<ROWS)&(h[None,:]<H),0.)
    count=tl.sum((x!=0).to(tl.int32),1)
    tl.store(Out+2*group,tl.sum((count>0).to(tl.int32)));tl.store(Out+2*group+1,tl.sum(count))


class CFSupportProbe:
    def __init__(self,stream):
        self.rows=[];self.stream=stream;original=stream.engine
        def engine(plan):
            e=original(plan)
            if not getattr(e,'support_wrapped',False):
                before=e.run_half
                def run(seat,*a,**kw):
                    out=before(seat,*a,**kw)
                    leaves=e.batch*len(e.tree.boundary)
                    counts=torch.empty(tr.cdiv(leaves,16),2,device='cuda',dtype=torch.int32)
                    if leaves:
                        _count[(len(counts),)](e.workspace[1-seat],e.tree.boundary,counts,e.tree.n,len(e.tree.boundary),
                                           leaves,len(e.d),tr.next_power_of_2(len(e.d)))
                    self.rows.append((seat,plan['second'],leaves,counts.sum(0)))
                    return out
                e.run_half=run;e.support_wrapped=True
            return e
        stream.engine=engine

    def result(self):
        torch.cuda.synchronize();rows=[]
        for seat,second,total,counts in self.rows:
            active,hands=counts.cpu().tolist()
            rows.append(dict(seat=seat,second=second,leaf_rows=total,active_leaf_rows=active,active_hand_entries=hands))
        return dict(rows=rows,leaf_rows=sum(r['leaf_rows'] for r in rows),
                    active_leaf_rows=sum(r['active_leaf_rows'] for r in rows),
                    active_hand_entries=sum(r['active_hand_entries'] for r in rows),
                    note='Exact-zero CF support only; no pruning was performed. Fresh-state throughput probe, not production.')
