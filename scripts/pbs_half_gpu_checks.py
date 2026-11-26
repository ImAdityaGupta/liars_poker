"""Fixed-policy CUDA parity checks, distinct from iterative trajectory parity."""
import torch
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_half_exact_search import ExactHalfBroadEngine
from scripts.pbs_half_oracle_audit import HalfOracleEngine
from scripts.pbs_half_explicit_game import HalfExtensionTree,extend_half_policy


@torch.no_grad()
def fixed_policy_gate(d,t,net,last,actor,depth=2):
    tree=SharedMassTree(d,t,last,actor,depth=depth,shared_calls=True)
    x=torch.rand(1,len(d),device=d.device);x/=x.sum(1,keepdim=True)
    y=torch.rand_like(x);y/=y.sum(1,keepdim=True)
    p=tree.normalize_strategy(torch.rand_like(tree.uniform))
    ap=tree.normalize_strategy(torch.rand_like(tree.uniform))
    b=ExactHalfBroadEngine(tree,net,1,graph=False,stable_numerics=True)
    reach=tree.reaches(p,x,y);ar=tree.reaches(ap,x,y)
    raw=lambda r:tuple(z[:,tree.boundary].reshape(-1,tree.h) for z in r)
    lv=b.oracle.values(raw(ar),raw(reach))
    v,q=tree.backup(p,reach,leaf_values=tuple(z.reshape(1,-1,len(d)) for z in lv))
    masses=(y@d.T,x@d)
    if depth==2:
        e=HalfOracleEngine(tree,net,1,graph=False);e.x.copy_(x);e.y.copy_(y);e.reset()
        cp=e.unpack(p);av=e.unpack(ap)
        e.p0.copy_(cp[0]);e.p1.copy_(cp[1])
        for s in (0,1):e.averages[0][s].copy_(av[s])
        e.phase=0;e.correcting=True;q0,q1,root=e.backup()
        errors=[float(((root[s]-v[s][:,0])/masses[s]).abs().max()) for s in (0,1)]
        errors.append(float(((q0[:,e.root_cols]-q[actor][:,e.root_edges])/masses[actor][:,None]).abs().max()))
        errors.append(float(((q1[:,e.reply_i,e.reply_j]-q[1-actor][:,e.reply_edges])/masses[1-actor][:,None]).abs().max()))
        err=max(errors);assert err<1e-5,(last,actor,'fixed-policy values/actions',err)
    else:
        # Explicitly expand the extra half-mixture decision. Use the average
        # profile ONLY to choose the suffix; score it with current-prefix play.
        fulltree=HalfExtensionTree(d,t,last,actor,free_depth=depth)
        full=extend_half_policy(fulltree,tree,ap,x,y,net.call_payoff)
        prefix=sum(len(level['edges']) for level in tree.levels[:depth])
        full[:,:prefix]=p[:,:prefix]
        vv,_=fulltree.backup(full,fulltree.reaches(full,x,y))
        err=max(float(((v[s][:,0]-vv[s][:,0])/masses[s]).abs().max()) for s in (0,1))
        assert err<1e-5,(last,actor,'explicit four-ply backup',err)
    return dict(last=last,actor=actor,depth=depth,normalized_value_error=err)
