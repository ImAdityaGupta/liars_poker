"""A011-shaped blocks with an explicit, fixed CALL/CONTINUE frontier game.

No neural inference, root gadget, hand pruning, or selective public expansion.
Private iterates are sampled once per block; beliefs use that iterate's matching
linear realization average. Frontier actions have their own regrets/averages.
"""
from itertools import combinations
import gc
import time

import torch

from scripts.pbs_gsg_search import GSGTree
from scripts.pbs_sog import SOGEngine
from scripts.pbs_strong_search import scheduled_updates


def packed_groups(entries, chunk, device):
    """Bucket by row count: batched GEMMs with less than 2x padding.

    Rows are independent public-history/batch entries. Grouping changes neither
    their ranges nor the hand reduction; no belief pooling is performed.
    """
    buckets={}
    for rows,*matrices in entries:
        for part in rows.split(chunk):
            if not len(part):continue
            width=1 << (len(part)-1).bit_length()
            buckets.setdefault(width,[]).append((part,matrices))
    result=[]
    for width,all_members in sorted(buckets.items()):
        # Bound temporary frontier q/regret buffers on the full opening.
        count=max(1,32768//width)
        for begin in range(0,len(all_members),count):
            members=all_members[begin:begin+count]
            index=torch.full((len(members),width),-1,device=device,dtype=torch.long)
            for i,(rows,_) in enumerate(members):index[i,:len(rows)]=rows
            valid=torch.where(index.flatten()>=0)[0]
            result.append(dict(shape=index.shape,safe=index.clamp_min(0).flatten(),valid=valid,
                rows=index.flatten()[valid],matrices=[torch.stack([m[j] for _,m in members])
                    for j in range(len(members[0][1]))]))
    return result


class MatrixBlockTree(GSGTree):
    """Uniform public tree supporting odd as well as even block depths."""
    def __init__(self, k, last, actor, device, depth):
        if depth < 1 or not -1 <= last < k or actor not in (0, 1):
            raise ValueError('Invalid block root/depth')
        self.k, self.last, self.actor = k, last, actor
        self.device = torch.device(device)
        self.base_depth, self.extensions = depth, ()
        remaining = k-last-1
        self.masks = tuple(sorted((sum(1 << j for j in cs)
            for n in range(min(depth, remaining)+1)
            for cs in combinations(range(remaining), n)), key=lambda m:(m.bit_count(), m)))
        index = {m:i for i,m in enumerate(self.masks)}
        self.n = len(self.masks); self.depth = max(m.bit_count() for m in self.masks)
        lasts = [last+m.bit_length() if m else last for m in self.masks]
        actors = [(actor+m.bit_count()) % 2 for m in self.masks]
        parent, child, column, boundary, degrees, offsets = [], [], [], [], [], []
        for node, mask in enumerate(self.masks):
            offsets.append(len(parent))
            if mask.bit_count() >= depth and lasts[node] < k-1:
                boundary.append(node); degrees.append(0); continue
            if lasts[node] >= 0:
                parent.append(node); child.append(-1); column.append(0)
            for c in range(lasts[node]+1, k):
                parent.append(node); child.append(index[mask | (1 << (c-last-1))]); column.append(c+1)
            degrees.append(len(parent)-offsets[-1])
        ids = lambda z:torch.tensor(z, device=device, dtype=torch.long)
        self.lasts, self.actors = ids(lasts), ids(actors)
        self.parent, self.child, self.column = ids(parent), ids(child), ids(column)
        self.boundary, self.degrees, self.offsets = ids(boundary), ids(degrees), ids(offsets)
        self.e = len(parent)
        self.seat_edges = [ids([i for i,p in enumerate(parent) if actors[p] == s]) for s in (0,1)]
        local = [0]*self.e
        for es in self.seat_edges:
            for j,i in enumerate(es.cpu().tolist()):local[i] = j
        self.local = ids(local)
        self.parents = [self.parent[es] for es in self.seat_edges]
        self.anchor = [self.local[self.offsets[p]] for p in self.parents]
        self.decision_nodes, self.decision_parent = [], []
        for p in self.parents:
            nodes, inv = torch.unique(p, sorted=True, return_inverse=True)
            self.decision_nodes.append(nodes); self.decision_parent.append(inv)
        self.levels = []
        for level in range(self.depth+1):
            ee = [i for i,p in enumerate(parent) if self.masks[p].bit_count() == level]
            calls = [i for i in ee if column[i] == 0]
            rr = ids([i for i in ee if column[i] != 0]); edges = ids(ee)
            groups = [(c, ids([i for i in calls if lasts[parent[i]] == c]))
                for c in sorted({lasts[parent[i]] for i in calls})]
            self.levels.append(dict(actor=(actor+level)%2, edges=edges, raises=rr,
                nodes=ids([i for i,m in enumerate(self.masks) if m.bit_count() == level]),
                calls=groups, local=self.local[edges], raise_local=self.local[rr],
                active_nodes=ids(sorted({parent[i] for i in ee}))))
        self.frontier_actor = (actor+depth)%2
        assert all(actors[i] == self.frontier_actor for i in boundary)


class MatrixBlockEngine(SOGEngine):
    """Ordinary alternating CFR+ in the fixed enlarged game; no CFR-AVG delta."""
    def __init__(self, tree, d, truth, batch=1, *, net, graph=True, leaf_chunk=8192,packed=True):
        super().__init__(tree,d,truth,batch,net=net,graph=graph,protected=None,call_batch=False)
        del self.leaf
        self.learned = False
        self.frontier_actor = tree.frontier_actor
        self.parts = [];self.packed=packed;entries=[]
        last = tree.lasts[tree.boundary].expand(batch,-1).reshape(-1)
        for c in last.unique().cpu().tolist():
            exact = net.call_utility[c]*d
            ids=torch.where(last==c)[0];entries.append((ids,exact,net.call_payoff[c]))
            for rows in ids.split(leaf_chunk):
                self.parts.append((rows, rows//len(tree.boundary),
                    tree.boundary[rows%len(tree.boundary)], exact, net.call_payoff[c]))
        shape = (len(last),2,len(d))
        self.choice_p = d.new_full(shape,.5)
        self.choice_reg = torch.zeros_like(self.choice_p)
        self.choice_sum = torch.zeros_like(self.choice_p)
        self.updating = False
        self.raw_beliefs = False
        self.leafpacks=packed_groups(entries,leaf_chunk,d.device) if packed else []
        for pack in self.leafpacks:
            pack['batch']=pack['safe']//len(tree.boundary)
            pack['node']=tree.boundary[pack['safe']%len(tree.boundary)]
        self.callpacks=[]
        for level in tree.levels:
            width=len(level['edges']);groups=[]
            for c,edges in level['calls']:
                rows=(edges-level['edges'][0])[None]+torch.arange(batch,device=d.device)[:,None]*width
                groups.append((rows.flatten(),self.u[c]*(1 if level['actor']==1 else -1)))
            packs=packed_groups(groups,leaf_chunk,d.device) if packed else []
            for pack in packs:
                pack['batch']=pack['safe']//width
                pack['edge']=level['edges'][pack['safe']%width]
            self.callpacks.append(packs)

    def reset(self,x,y):
        super().reset(x,y)
        self.choice_p.fill_(.5);self.choice_reg.zero_();self.choice_sum.zero_()

    def choice_average(self):
        mass=self.choice_sum.sum(1,keepdim=True)
        return torch.where(mass>0,self.choice_sum/mass.clamp_min(torch.finfo(mass.dtype).tiny),.5)

    def leaves(self,reaches,seat):
        if not len(self.tree.boundary):return None
        if self.packed:return self.packed_leaves(reaches,seat)
        result=self.d.new_empty(self.batch*len(self.tree.boundary),self.hands[seat])
        actor=self.frontier_actor
        for rows,bb,nn,exact,learned in self.parts:
            if self.updating:p=self.choice_p[rows]
            else:
                sums=self.choice_sum[rows];mass=sums.sum(1,keepdim=True)
                p=torch.where(mass>0,sums/mass.clamp_min(torch.finfo(mass.dtype).tiny),.5)
            if seat == actor:
                opp=reaches[1-actor][bb,nn]
                q=torch.stack((opp@exact.T,opp@learned.T),1)
                result[rows]=(q*p).sum(1)
                if self.updating:
                    delta=q-q[:,:1]
                    advantage=delta-(delta*p).sum(1,keepdim=True)
                    # Cancellation can make q tiny although its dot products
                    # contain appreciable positive and negative payoff mass.
                    # Scale the tie floor by compatible counterfactual mass.
                    eps=8*torch.finfo(q.dtype).eps*(opp@self.d.T)[:,None]
                    advantage=torch.where(advantage.abs()>eps,advantage,0.)
                    reg=(self.choice_reg[rows]+advantage).clamp_min_(0)
                    self.choice_reg[rows]=reg
                    mass=reg.sum(1,keepdim=True)
                    self.choice_p[rows]=torch.where(mass>0,reg/mass.clamp_min(1e-30),.5)
            else:
                own=reaches[actor][bb,nn]
                result[rows]=-(own*p[:,0])@exact-(own*p[:,1])@learned
        return result.reshape(self.batch,len(self.tree.boundary),self.hands[seat])

    def packed_leaves(self,reaches,seat):
        actor=self.frontier_actor;h=self.hands[seat]
        result=self.d.new_empty(self.batch*len(self.tree.boundary),h)
        for pack in self.leafpacks:
            shape=(*pack['shape'],h);ids=pack['safe'];valid=pack['valid'];rows=pack['rows']
            if self.updating:p=self.choice_p[ids].reshape(*pack['shape'],2,h)
            else:
                sums=self.choice_sum[ids].reshape(*pack['shape'],2,h);mass=sums.sum(2,keepdim=True)
                p=torch.where(mass>0,sums/mass.clamp_min(torch.finfo(mass.dtype).tiny),.5)
            exact,learned=pack['matrices']
            if seat==actor:
                opp=reaches[1-actor][pack['batch'],pack['node']].reshape(shape)
                q=torch.stack((torch.bmm(opp,exact.transpose(1,2)),torch.bmm(opp,learned.transpose(1,2))),2)
                result[rows]=(q*p).sum(2).reshape(-1,h)[valid]
                if self.updating:
                    q=q.reshape(-1,2,h)[valid];pp=p.reshape(-1,2,h)[valid]
                    delta=q-q[:,:1];advantage=delta-(delta*pp).sum(1,keepdim=True)
                    compatible=(opp.reshape(-1,h)[valid]@self.d.T)[:,None]
                    eps=8*torch.finfo(q.dtype).eps*compatible
                    reg=(self.choice_reg[rows]+torch.where(advantage.abs()>eps,advantage,0.)).clamp_min_(0)
                    self.choice_reg[rows]=reg;mass=reg.sum(1,keepdim=True)
                    self.choice_p[rows]=torch.where(mass>0,reg/mass.clamp_min(1e-30),.5)
            else:
                own=reaches[actor][pack['batch'],pack['node']].reshape(shape)
                value=-torch.bmm(own*p[:,:,0],exact)-torch.bmm(own*p[:,:,1],learned)
                result[rows]=value.reshape(-1,h)[valid]
        return result.reshape(self.batch,len(self.tree.boundary),h)

    def backup(self,p,reaches,seat,leaves,best_response=False,*,initial_values=None):
        if not self.packed:return super().backup(p,reaches,seat,leaves,best_response,initial_values=initial_values)
        tr=self.tree;h=self.hands[seat]
        v=self.d.new_zeros(self.batch,tr.n,h) if initial_values is None else initial_values
        own_q=torch.zeros_like(p[seat])
        if len(tr.boundary) and leaves is not None:v[:,tr.boundary]=leaves
        for level,parts,packs in reversed(list(zip(tr.levels,self.backup_chunks,self.callpacks))):
            actor,edges,rr=level['actor'],level['edges'],level['raises']
            if not len(edges):continue
            q=self.d.new_zeros(self.batch,len(edges),h);start=edges[0]
            for pack in packs:
                bb,ee=pack['batch'],pack['edge'];f=reaches[1-seat][bb,tr.parent[ee]]
                if actor!=seat:f=f*p[actor][bb,tr.local[ee]]
                u=pack['matrices'][0];f=f.reshape(*pack['shape'],h)
                value=torch.bmm(f,u.transpose(1,2)) if seat==0 else -torch.bmm(f,u)
                q.reshape(-1,h)[pack['rows']]=value.reshape(-1,h)[pack['valid']]
            for begin in range(0,len(rr),8192):
                sub=rr[begin:begin+8192];q[:,sub-start]=v[:,tr.child[sub]]
            if actor==seat:
                own_q[:,level['local']]=q
                if best_response:
                    v[:,level['active_nodes']]=-torch.inf
                    v.scatter_reduce_(1,tr.parent[edges][None,:,None].expand_as(q),q,reduce='amax',include_self=True)
                else:
                    for part in parts:v.index_add_(1,tr.parent[edges[part]],q[:,part]*p[actor][:,level['local'][part]])
            else:v.index_add_(1,tr.parent[edges],q)
            del q
        return v,own_q

    def step(self,observer=None):
        tr=self.tree;weight=self.counter+1
        self.updating=True
        for seat in (0,1):
            reach=self.reaches(self.p,*self.ones)
            if seat == 0:
                for s in (0,1):
                    for begin in range(0,len(tr.parents[s]),8192):
                        sl=slice(begin,begin+8192)
                        self.sums[s][:,sl].add_(weight*reach[s][:,tr.parents[s][sl]]*self.p[s][:,sl])
                # Relative reach preserves counterfactual zero-own-support rows.
                if self.packed:
                    for pack in self.leafpacks:
                        rows=pack['rows'];bb=rows//len(tr.boundary);nn=tr.boundary[rows%len(tr.boundary)]
                        self.choice_sum[rows] += weight*reach[self.frontier_actor][bb,nn,None]*self.choice_p[rows]
                else:
                    for rows,bb,nn,_,_ in self.parts:
                        self.choice_sum[rows] += weight*reach[self.frontier_actor][bb,nn,None]*self.choice_p[rows]
                if observer is not None:
                    observer(self.p,tuple(self.sums) if self.raw_beliefs else self.average())
            reach[0].mul_(self.x[:,None]);reach[1].mul_(self.y[:,None])
            leaves=self.leaves(reach,seat)
            values,q=self.backup(self.p,reach,seat,leaves)
            scale=reach[1-seat][:,tr.decision_nodes[seat]]@(self.d.T if seat==0 else self.d)
            del leaves,values,reach
            parents=tr.decision_parent[seat]
            delta=q-q[:,tr.anchor[seat]]
            mass=q.new_zeros(self.batch,len(tr.decision_nodes[seat]),self.hands[seat])
            weighted=torch.zeros_like(mass)
            mass.index_add_(1,parents,self.p[seat]);weighted.index_add_(1,parents,delta*self.p[seat])
            advantage=delta-(weighted/mass.clamp_min(torch.finfo(q.dtype).tiny))[:,parents]
            del delta,weighted
            del mass
            advantage=torch.where(advantage.abs()>8*torch.finfo(q.dtype).eps*scale[:,parents],advantage,0.)
            del q,scale
            self.reg[seat].add_(advantage).clamp_min_(0);del advantage
            self.p[seat].copy_(self.normalize(self.reg[seat],seat))
        self.counter.add_(1);self.updating=False

    @torch.no_grad()
    def inspect(self):
        self.updating=False
        p=self.average();reach=self.reaches(p,self.x,self.y);values=[];br=[]
        for seat in (0,1):
            leaves=self.leaves(reach,seat)
            values.append(self.backup(p,reach,seat,leaves)[0])
            if leaves is not None and seat == self.frontier_actor:
                leaves=leaves.clone();flat=leaves.reshape(-1,self.hands[seat])
                for rows,bb,nn,exact,learned in self.parts:
                    opp=reach[1-seat][bb,nn]
                    flat[rows]=torch.maximum(opp@exact.T,opp@learned.T)
            br.append(self.backup(p,reach,seat,leaves,best_response=True)[0])
        return p,reach,values,br

    def checkpoint_state(self):
        out=super().checkpoint_state()
        for name in ('choice_reg','choice_sum'):out[name]=getattr(self,name).detach().to('cpu',copy=True)
        return out

    @torch.no_grad()
    def stream(self,x,y,updates,requests,consume,log=None,raw_beliefs=False,resume=None,checkpoint=None,checkpoint_every=512):
        self.prepare_graph(x,y);self.reset(x,y);self.raw_beliefs=raw_beliefs
        start_update=0
        if resume is not None:
            for name in ('reg','sums'):
                for dst,src in zip(getattr(self,name),resume[name]):dst.copy_(src)
            for name in ('choice_reg','choice_sum'):getattr(self,name).copy_(resume[name])
            self.counter.copy_(resume['counter']);start_update=int(self.counter)
            for s in (0,1):self.p[s].copy_(self.normalize(self.reg[s],s))
            mass=self.choice_reg.sum(1,keepdim=True)
            self.choice_p.copy_(torch.where(mass>0,self.choice_reg/mass.clamp_min(1e-30),.5))
        assert all(start_update < i <= updates for i in requests)
        began=time.perf_counter()
        for it in range(start_update+1,updates+1):
            if it in requests:self.step(lambda p,b:consume(it,requests[it],p,b))
            elif self.graphs:self.graphs[True].replay()
            else:self.step()
            if log and (it==start_update+1 or it%64==0 or it==updates):
                if x.is_cuda:torch.cuda.synchronize()
                log(kind='matrix_block_search',last=self.tree.last,depth=self.tree.depth,
                    edges=self.tree.e,update=it,updates=updates,seconds=time.perf_counter()-began,
                    peak_gib=torch.cuda.max_memory_allocated()/2**30 if x.is_cuda else 0.)
            if checkpoint and (it%checkpoint_every==0 or it==updates):checkpoint(self.checkpoint_state())


class MatrixBlockSearch:
    def __init__(self,d,truth,net,*,updates=4096,graph=True,leaf_chunk=8192,log=None):
        self.d,self.t,self.net=d,truth,net
        self.updates,self.graph,self.leaf_chunk=updates,graph,leaf_chunk
        self.log=log or (lambda **kw:None)

    def depth(self,last):
        remaining=self.t.shape[-1]-last-1
        return 4 if last<0 else 2 if remaining>20 else 3 if remaining>8 else max(1,min(4,remaining))

    def budget(self,last,updates=None):return min(self.updates if updates is None else updates,scheduled_updates(last))

    def clear(self):pass

    def prepare(self,last,actor,x,y,*,extensions=None):
        if extensions:raise ValueError('Uniform blocks do not have selective extensions')
        began=time.perf_counter();tr=MatrixBlockTree(self.t.shape[-1],last,actor,self.d.device,self.depth(last))
        engine=MatrixBlockEngine(tr,self.d,self.t,len(x),net=self.net,
            graph=self.graph and last>=0,leaf_chunk=self.leaf_chunk)
        mapping=dict(p1=torch.arange(len(self.d),device=self.d.device),p2=torch.arange(len(self.d),device=self.d.device),
            discarded_mass=x.new_zeros(len(x)),full_sizes=tuple(self.d.shape))
        return engine,x,y,mapping,dict(last=last,actor=actor,depth=tr.depth,edges=tr.e,nodes=tr.n,
            frontier=len(tr.boundary),frontier_actor=tr.frontier_actor,hands=list(self.d.shape),
            setup_seconds=time.perf_counter()-began,leaf='explicit_call_or_fixed_M',gadget=False)


class MatrixBlockRows:
    """Direct full-hand view; no unused compressed-hand fallbacks."""
    def __init__(self,tree,p,b,raw_beliefs=True):
        self.tree,self.p,self.b,self.raw_beliefs=tree,p,b,raw_beliefs
        if not hasattr(tree,'cpu_layout'):
            tree.cpu_layout={name:getattr(tree,name).cpu().tolist()
                for name in ('offsets','degrees','child','actors')}
        self.offset=tree.cpu_layout['offsets'];self.degree=tree.cpu_layout['degrees']
        self.children=tree.cpu_layout['child'];self.actors=tree.cpu_layout['actors']

    def rows(self,node):
        start=self.offset[node];n=self.degree[node];actor=self.actors[node]
        local=self.tree.local[start:start+n];p=self.p[actor][:,local];b=self.b[actor][:,local]
        if self.raw_beliefs:
            mass=b.sum(1,keepdim=True)
            b=torch.where(mass>0,b/mass.clamp_min(torch.finfo(b.dtype).tiny),1/n)
        return self.tree.column[start:start+n],p,b
