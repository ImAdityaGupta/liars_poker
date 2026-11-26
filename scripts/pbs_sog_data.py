"""Distinct real-PBS capture and population-aware teacher scheduling.

No fabricated ranges, hidden hands, or evaluation opponents enter this queue.
An input is identified by both normalized hand factors, latest claim and actor.
"""
import hashlib
from collections import Counter, defaultdict
import torch
from scripts.pbs18_value_v2 import valid_range


def input_key(row):
    h=hashlib.sha256(f"{int(row['last'])},{int(row['actor'])}:".encode())
    for seat in ('x','y'):
        h.update(row[seat].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def capture_frontier(solution,count,round_id,source='frontier',exploration=.25,roots=None,sample_id=0):
    """Sample without replacement from actual final-average frontier PBSs.

    Uniform exploration is over positive-joint-reach frontier nodes. It does
    not alter the range supplied to the independent teacher.
    """
    e=solution.e;ii=e.tree.boundary
    if not len(ii) or not count:return []
    rx,ry=(r[:,ii].reshape(-1,r.shape[-1]) for r in solution.reach)
    mass=((rx@e.d)*ry).sum(-1)
    valid=torch.where(torch.isfinite(mass)&(mass>0))[0]
    if not len(valid):return []
    weights=(1-exploration)*mass[valid]/mass[valid].sum()+exploration/len(valid)
    # Capture is reproducible even if an evicted policy block is recomputed.
    generator=torch.Generator(device=mass.device)
    generator.manual_seed(((round_id+2)*1000003+int(solution.history)+len(rx)+sample_id*7919)%(2**63-1))
    flat=valid[torch.multinomial(weights,min(count,len(valid)),replacement=False,generator=generator)]
    x,y=valid_range(rx[flat]).cpu(),valid_range(ry[flat]).cpu()
    nodeids=ii[flat%len(ii)].cpu().tolist();lasts=e.tree.lasts[ii][flat%len(ii)].cpu().tolist()
    joint=mass[flat].cpu().tolist();batchids=(flat//len(ii)).cpu().tolist();out=[]
    for j,node in enumerate(nodeids):
        root_history=solution.history if roots is None else int(roots[batchids[j]]['history'])
        history=root_history|(e.tree.masks[node]<<(e.tree.last+1))
        row=dict(last=int(lasts[j]),actor=int(e.tree.actors[node]),x=x[j].clone(),y=y[j].clone(),
                 ply=history.bit_count(),history=history,source=source,generation=round_id,
                 joint_reach=float(joint[j]),origin=str(root_history))
        row['key']=input_key(row);out.append(row)
    return out


@torch.no_grad()
def capture_anchors(solution,round_id):
    # Opening V is never queried by the actual agent. Do not waste teacher
    # work relabeling a single uniform opening at every learning round.
    if solution.history==0:return []
    e=solution.e;out=[]
    x,y=(valid_range(r[:,0]).cpu() for r in solution.reach)
    for i in range(e.batch):
        row=dict(last=e.tree.last,actor=e.tree.actor,x=x[i].clone(),y=y[i].clone(),
                 ply=solution.history.bit_count(),history=solution.history,source='visited_anchor',
                 generation=round_id,joint_reach=1.,origin=str(solution.history))
        row['key']=input_key(row);out.append(row)
    return out


def band(row):
    ply=row.get('ply',100)
    return 'early' if ply<=4 else 'middle' if ply<=8 else 'late'


class CandidatePool:
    def __init__(self,rows=(),capacity=32768):
        self.capacity=capacity;self.rows={};self.duplicates=0;self.added=0
        self.add(rows)

    def add(self,rows,excluded=()):
        for row in rows:
            key=row.get('key') or input_key(row);row=dict(row,key=key)
            if key in excluded:continue
            if key in self.rows:
                self.duplicates+=1
                # Preserve earlier provenance for quotas, and oldest queue age.
                if row.get('ply',100)<self.rows[key].get('ply',100):
                    row['generation']=min(row.get('generation',0),self.rows[key].get('generation',0));self.rows[key]=row
                continue
            self.rows[key]=row;self.added+=1
        if len(self.rows)>self.capacity:
            # Stratified retention: keep recent evidence in each ply band.
            grouped=defaultdict(list)
            for key,row in self.rows.items():grouped[band(row)].append((key,row))
            kept={};quota=self.capacity//3
            for values in grouped.values():
                values.sort(key=lambda v:v[1].get('generation',0),reverse=True);kept.update(values[:quota])
            remaining=[v for k,v in self.rows.items() if k not in kept]
            remaining.sort(key=lambda v:v.get('generation',0),reverse=True)
            for row in remaining[:self.capacity-len(kept)]:kept[row['key']]=row
            self.rows=kept

    def choose(self,*,batch,min_batch,remaining,round_id,used,terminal_used,terminal_cap,k=69,terminal_cutoff=10):
        groups=defaultdict(list)
        for row in self.rows.values():groups[row['last'],row['actor']].append(row)
        candidates=[]
        for (last,actor),rows in groups.items():
            terminal=k-last-1<=terminal_cutoff
            allowed=min(batch,remaining,terminal_cap-terminal_used if terminal else batch)
            if allowed<=0:continue
            # Weighted-fair ply quotas; within a quota prefer fresh queue age.
            total=max(1,sum(used.values()))
            desired={'early':.45,'middle':.35,'late':.20}
            rows.sort(key=lambda r:(-(desired[band(r)]-used.get(band(r),0)/total),r.get('generation',0),r['key']))
            n=min(allowed,len(rows));age=max(round_id-r.get('generation',round_id) for r in rows)
            # Do not routinely flush tiny groups. Rare inputs can age through.
            if n<min(min_batch,allowed) and age<2:continue
            selected=rows[:n]
            deficit=sum(desired[band(r)]-used.get(band(r),0)/total for r in selected)/n
            score=2*deficit+min(1,len(rows)/max(1,batch))+.08*min(age,8)
            candidates.append((score,last,actor,selected,terminal))
        if not candidates:return [],False
        _,_,_,rows,terminal=max(candidates,key=lambda v:(v[0],-v[1],-v[2]))
        return rows,terminal

    def commit(self,rows):
        for row in rows:self.rows.pop(row['key'],None)

    def snapshot(self):return list(self.rows.values())

    def describe(self):
        groups=Counter((r['last'],r['actor']) for r in self.rows.values())
        return dict(pending=len(self.rows),groups=len(groups),full_groups=sum(n>=64 for n in groups.values()),
                    sources=dict(Counter(r['source'] for r in self.rows.values())),
                    ply_bands=dict(Counter(band(r) for r in self.rows.values())),duplicates=self.duplicates)
