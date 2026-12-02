"""Bulk regret transfer for unchanged full legal-action lists."""
import numpy as np
import torch

@torch.no_grad()
def transfer_large(old,new,*,chunk_edges=4096):
    # A compiled full-size engine may leave only tens of MiB free. The old
    # 65,536-edge temporary used 62MiB for one 246-hand game, and failed at
    # the final growth transition despite the solver itself fitting. Bound
    # the temporary by bytes as well as edges; arithmetic is unchanged.
    row_bytes=max(z.shape[0]*z.shape[-1]*z.element_size() for z in new.reg)
    chunk_edges=max(1,min(chunk_edges,(4*2**20)//row_bytes))
    if new.reg[0].is_cuda:
        torch.cuda.synchronize();torch.cuda.empty_cache()
    for seat in (0,1):
        oldnodes=old.tree.decision_nodes[seat].cpu().numpy()
        newnodes=new.tree.decision_nodes[seat].cpu().numpy()
        oldstarts=old.tree.local[old.tree.offsets[old.tree.decision_nodes[seat]]].cpu().numpy()
        newstarts=new.tree.local[new.tree.offsets[new.tree.decision_nodes[seat]]].cpu().numpy()
        olddegrees=old.tree.degrees[old.tree.decision_nodes[seat]].cpu().numpy()
        degrees=new.tree.degrees[new.tree.decision_nodes[seat]].cpu().numpy()
        bymask={old.tree.masks[n]:(int(start),int(degree)) for n,start,degree in zip(oldnodes,oldstarts,olddegrees)}
        matches=[]
        for n,start,degree in zip(newnodes,newstarts,degrees):
            prior=bymask.get(new.tree.masks[n])
            if prior is not None:
                assert prior[1]==degree,'An existing legal-action list changed'
                matches.append((prior[0],int(start),int(degree)))
        if matches:
            starts=np.asarray(matches,dtype=np.int64);sizes=starts[:,2]
            group=np.repeat(np.arange(len(sizes)),sizes)
            within=np.arange(int(sizes.sum()))-np.repeat(np.cumsum(sizes)-sizes,sizes)
            aa=starts[group,0]+within;bb=starts[group,1]+within
            for begin in range(0,len(aa),chunk_edges):
                source=torch.from_numpy(aa[begin:begin+chunk_edges]).to(old.reg[seat].device)
                target=torch.from_numpy(bb[begin:begin+chunk_edges]).to(new.reg[seat].device)
                new.reg[seat][:,target]=old.reg[seat][:,source].to(new.reg[seat].device)
        new.normalize(new.reg[seat],seat,out=new.p[seat])
    new.gadget_reg.copy_(old.gadget_reg);new.gadget_p.copy_(old.gadget_p)

@torch.no_grad()
def restore_large(e,state):
    for name in ('reg','sums'):
        for dst,src in zip(getattr(e,name),state[name]):dst.copy_(src)
    for name in ('choice_reg','choice_sum','gadget_reg','gadget_p','gadget_sum'):
        getattr(e,name).copy_(state[name])
    e.counter.fill_(state['counter'])
    for seat in (0,1):e.normalize(e.reg[seat],seat,out=e.p[seat])
    e.update_choice_policy()
