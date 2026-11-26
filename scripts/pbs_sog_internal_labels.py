"""Condition a solved explicit game at expanded even-ply interior states.

These are values of the same complete averaged strategy, with the inherited
public beliefs. The local BR residual tests equilibrium quality in that exact
restricted subtree. It is not an error bound against the full real game.
"""
import torch
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs_sog_data import input_key
from scripts.pbs_gsg_search import GSGTree


@torch.no_grad()
def interior_candidates(solution,root_histories=None,generation=0,gap_limit=.01,reach_limit=1e-6,max_per_root=32):
    e=solution.e;tr=e.tree
    if solution.protected is not None:raise ValueError('Gadget-conditioned values are not unconstrained PBS labels')
    nodes=[n for n,m in enumerate(tr.masks) if m and m.bit_count()%2==0 and int(tr.degrees[n])>1]
    if not nodes:return [],dict(eligible=0,accepted=0)
    ids=torch.tensor(nodes,device=e.d.device);rx,ry=(r[:,ids] for r in solution.reach)
    m0,m1=ry@e.d.T,rx@e.d;joint=(rx*m0).sum(-1)
    root_joint=(e.base[0]*(e.base[1]@e.d.T)).sum(-1)
    relative=joint/root_joint[:,None].clamp_min(1e-30)
    gap=sum((solution.br[s][:,ids]*(rx,ry)[s]).sum(-1) for s in (0,1))/joint.clamp_min(1e-30)
    admissible=(relative>=reach_limit)&(gap<=gap_limit)&(gap>=-1e-4)
    out=[]
    for b in range(e.batch):
        positions=torch.where(admissible[b])[0]
        positions=positions[relative[b,positions].argsort(descending=True)][:max_per_root]
        for pos in positions.cpu().tolist():
            n=nodes[pos];root=solution.history if root_histories is None else int(root_histories[b])
            history=root|(tr.masks[n]<<(tr.last+1))
            row=dict(last=int(tr.lasts[n]),actor=int(tr.actors[n]),history=history,ply=history.bit_count(),
                x=valid_range(rx[b,pos][None])[0].cpu(),y=valid_range(ry[b,pos][None])[0].cpu(),
                v0=(solution.values[0][b,n]/m0[b,pos].clamp_min(1e-30)).cpu(),
                v1=(solution.values[1][b,n]/m1[b,pos].clamp_min(1e-30)).cpu(),
                local_gap=float(gap[b,pos]),relative_reach=float(relative[b,pos]),
                source='solved_interior',generation=generation,node=n,batch_index=b,
                teacher_updates=int(e.counter),
                target='explicit_game_average_policy_inherited_subtree')
            row['key']=input_key(row);out.append(row)
    return out,dict(eligible=e.batch*len(nodes),accepted=len(out),
        reached=int((relative>=reach_limit).sum()),gap_qualified=int(admissible.sum()))


def inherited_tree(tree,node):
    """Exactly the old node's descendants, with its two-ply expansions intact."""
    mask=tree.masks[node];offset=mask.bit_length()
    if mask.bit_count()%2 or int(tree.degrees[node])<=1:raise ValueError('Expanded even interior node required')
    extensions=[]
    for n,m in enumerate(tree.masks):
        if m==mask or m&mask!=mask:continue
        suffix=m^mask
        if suffix and (suffix&((1<<offset)-1)):
            continue  # Shares these claims but is not a descendant history.
        local=suffix>>offset
        if local.bit_count()>=2 and local.bit_count()%2==0 and int(tree.degrees[n])>1:
            extensions.append(local)
    return GSGTree(tree.k,int(tree.lasts[node]),int(tree.actors[node]),tree.device,2,extensions)
