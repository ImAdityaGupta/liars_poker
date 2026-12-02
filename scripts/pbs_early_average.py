"""Exact online averages for plies 3/4, with a small reusable GPU staging area.

Each player has made no move inside this two-ply suffix yet, so own reach at
every corresponding decision is exactly its two-claim prefix reach. This
stores only real-action averages, not another copy of the six-ply solver.
"""
import torch
import triton as tr
import triton.language as tl


@tr.jit
def _add(S,P,Prefix,W,E:tl.constexpr,FULL:tl.constexpr,H:tl.constexpr,N:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);ok=i<N
    hand=i%H;edge=(i//H)%E;batch=i//(E*H)
    p=tl.load(P+(batch*FULL+edge)*H+hand,ok,0.)
    own=tl.load(Prefix+batch*H+hand,ok,0.)
    tl.store(S+i,tl.load(S+i,ok,0.)+(W*own)*p,ok)


class EarlyAverages:
    def __init__(self,plans,h,k,device='cuda',*,pinned=False,resident=False):
        self.plans,self.h,self.k,self.device=plans,h,k,device
        self.widths=[(k-p['second'],(k-p['second']-1)*(k-p['second'])//2) for p in plans]
        sizes=[p['batch']*sum(w)*h for p,w in zip(plans,self.widths)]
        self.resident=resident
        self.host=torch.zeros(sum(sizes),dtype=torch.float32,device=device if resident else 'cpu',pin_memory=pinned and not resident)
        self.direct=pinned
        self.rows=[];at=0
        for p,w in zip(plans,self.widths):
            pair=[]
            for n in w:
                size=p['batch']*n*h;pair.append(self.host[at:at+size].view(p['batch'],n,h));at+=size
            self.rows.append(pair)
        cap=max(p['batch']*max(w)*h for p,w in zip(plans,self.widths))
        self.gpu=torch.empty(cap,device=device);self.pinned=torch.empty(cap,pin_memory=True)

    def synchronize(self):
        if self.direct:torch.cuda.current_stream().synchronize()

    def reset(self):
        self.synchronize();self.host.zero_()

    @torch.no_grad()
    def record(self,pi,e,prefix,counter,*,seats=(0,1)):
        for seat in seats:
            host=self.rows[pi][seat];n=host.numel()
            if not n:continue
            if self.resident:
                _add[(tr.cdiv(n,256),)](host,e.p[seat],prefix[seat],float(counter+1),host.shape[1],
                    e.p[seat].shape[1],self.h,n,256,enable_fp_fusion=False)
                continue
            pinned=host.reshape(-1) if self.direct else self.pinned[:n];gpu=self.gpu[:n]
            if not self.direct:pinned.copy_(host.reshape(-1))
            gpu.copy_(pinned,non_blocking=True)
            _add[(tr.cdiv(n,256),)](gpu,e.p[seat],prefix[seat],float(counter+1),host.shape[1],
                e.p[seat].shape[1],self.h,n,256,enable_fp_fusion=False)
            pinned.copy_(gpu,non_blocking=True)
            if not self.direct:
                torch.cuda.current_stream().synchronize();host.reshape(-1).copy_(pinned)

    @torch.no_grad()
    def probabilities(self,pi):
        self.synchronize()
        from scripts.pbs_large_choice import _normalize
        out=[];n=self.k-self.plans[pi]['second']-1
        for seat,host in enumerate(self.rows[pi]):
            z=self.gpu[:host.numel()].view_as(host);z.copy_(host)
            degrees=torch.tensor([n+1] if seat==0 else list(range(n,0,-1)),device=self.device,dtype=torch.int32)
            starts=torch.cat((degrees.new_zeros(1),degrees.cumsum(0)[:-1])).to(torch.int32)
            _normalize[(len(starts),len(z),tr.cdiv(self.h,128))](z,z,starts,degrees,z.shape[1],self.h,
                len(starts),tr.next_power_of_2(n+1),128,enable_fp_fusion=False)
            out.append(z.cpu())
        return out

    def export(self,folder):
        from scripts.pbs_paged_policy import save_page
        pages={}
        for pi,plan in enumerate(self.plans):
            meta=save_page(folder/f'early_{pi}.page',dict(p=self.probabilities(pi)))
            for row,history in enumerate(plan['histories']):pages[str(history)]={**meta,'row':row,'last':plan['second']}
        return pages
