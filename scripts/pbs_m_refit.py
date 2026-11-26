"""Average-profile teacher extraction and projected, support-aware M fitting.

No live policy or solver source is modified by these helpers. Values are backed
up under the full frozen average (including CALL/M), not BR/gadget bounds.
"""
import hashlib
import numpy as np
import torch


@torch.no_grad()
def freeze_average(e):
    """Destructively discard scratch in an independent analysis engine only."""
    e.close()
    e.reg.clear(); e.p.clear(); e.choice_reg = None; e.choice_p = None
    p = e.average(); e.sums.clear()
    cp = e.choice_sum
    for begin in range(0, len(cp), 4096):
        z = cp[begin:begin+4096]
        mass = z.sum(1, keepdim=True)
        z.div_(mass.clamp_min(1e-30)); z.masked_fill_(mass <= 0, .5)
    e.choice_average = lambda: cp
    roots = e.entered(average=True)
    return p, e.reaches(p, *roots)


@torch.no_grad()
def backup_values(e, p, reach, seat, *, best_response=False, return_q=False):
    initial = e.d.new_empty(e.batch, e.tree.n, e.hands[seat])
    if not e.fused:
        initial.zero_()  # Reference backup accumulates; fused backup overwrites.
    if len(e.tree.boundary):
        e.leaves(reach, seat, initial_values=initial,
                 best_response=best_response and seat == e.tree.actor)
    if not e.fused:
        # The reference CPU path has no return_q argument; small tests only.
        return e.backup(p, reach, seat, None, best_response,
                        initial_values=initial)
    return e.backup(p, reach, seat, None, best_response,
                    initial_values=initial, return_q=return_q)


@torch.no_grad()
def normalized_targets(d, x, y, v0, v1):
    """Own factors may contain zeros; mask only zero opponent compatibility."""
    masses = (y @ d.T, x @ d)
    support = [z > 1e-30 for z in masses]
    values = [torch.where(ok, v / m.clamp_min(1e-30), 0.)
              for v, m, ok in zip((v0, v1), masses, support)]
    xx = x / x.sum(-1, keepdim=True).clamp_min(1e-30)
    yy = y / y.sum(-1, keepdim=True).clamp_min(1e-30)
    return xx, yy, values, support


@torch.no_grad()
def node_mass(d, reach, ids, chunk=8192):
    result = []
    for ii in ids.split(chunk):
        result.append(((reach[0][:, ii] @ d) * reach[1][:, ii]).sum(-1).mean(0).cpu())
    return torch.cat(result).double().numpy() if result else np.empty(0)


@torch.no_grad()
def proposal_scores(e, p, reach, ids, progress=lambda **k: None):
    """Ordinary and unilateral best-response reach, evaluated at chosen nodes."""
    root_mass = float(((e.base[0] @ e.d) * e.base[1]).sum(-1).mean())
    scores = [node_mass(e.d, reach, ids) / root_mass]
    for seat in (0, 1):
        progress(stage='teacher_deviation_backup', seat=seat)
        v, q = backup_values(e, p, reach, seat, best_response=True, return_q=True)
        del v
        groups = e.tree.decision_parent[seat]
        maxima = q.new_full((e.batch, len(e.tree.decision_nodes[seat]), e.hands[seat]), -torch.inf)
        maxima.scatter_reduce_(1, groups[None, :, None].expand_as(q), q,
                               reduce='amax', include_self=True)
        for begin in range(0, q.shape[1], 8192):
            sl = slice(begin, begin+8192)
            q[:, sl] = (q[:, sl] == maxima[:, groups[sl]]).to(q.dtype)
        del maxima
        e.normalize(q, seat, out=q)
        if e.fused:
            from scripts.pbs_large_choice import _reach, tr
            r = torch.empty_like(reach[seat]); r[:, 0] = e.base[seat]
            for level, (parent, child, local) in zip(e.tree.levels, e.level_maps):
                if not len(parent):
                    continue
                size = e.batch * len(parent) * e.hands[seat]
                _reach[(tr.cdiv(size, 256),)](r, q, parent, child, local,
                    len(parent), e.tree.n, q.shape[1], e.hands[seat],
                    seat == level['actor'], size, 256, enable_fp_fusion=False)
        else:
            profile = list(p); profile[seat] = q
            r = e.reaches(profile, *e.base)[seat]
        rr = list(reach); rr[seat] = r
        scores.append(node_mass(e.d, rr, ids) / root_mass)
        del rr, r, q
    return np.stack(scores)


def select_nodes(indices, plies, scores, count, seed=251125):
    """Unique, ply-stratified weighted sample; labels keep teacher PBSs."""
    rng = np.random.default_rng(seed)
    weights = np.maximum(scores, 0.)
    for k in range(3):
        total = weights[k].sum()
        weights[k] = weights[k]/total if total > 0 else np.full(len(indices), 1/len(indices))
    w = np.array([.5, .25, .25]) @ weights
    # Positive sampling support, not an exploration floor in the solved game.
    w = w + 1e-14/max(1,len(w))
    budgets = {2: .05, 3: .10, 4: .40, 5: .15, 6: .25, 7: .05}
    chosen = []
    for ply, share in budgets.items():
        rows = np.flatnonzero(plies == ply)
        n = min(len(rows), int(count*share))
        if not n:
            continue
        ww = w[rows]; ww = ww / ww.sum() if ww.sum() > 0 else None
        chosen.extend(rng.choice(rows, n, replace=False, p=ww).tolist())
    remaining = np.setdiff1d(np.arange(len(indices)), chosen)
    n = min(len(remaining), count-len(chosen))
    if n:
        ww = w[remaining]; ww = ww/ww.sum() if ww.sum() > 0 else None
        chosen.extend(rng.choice(remaining, n, replace=False, p=ww).tolist())
    chosen = np.asarray(sorted(chosen), dtype=np.int64)
    return chosen, w


class MatrixData:
    def __init__(self, d, rows):
        self.rows = rows
        self.x = torch.stack([r['x'] for r in rows]).to(d)
        self.y = torch.stack([r['y'] for r in rows]).to(d)
        self.x /= self.x.sum(1,keepdim=True).clamp_min(1e-30)
        self.y /= self.y.sum(1,keepdim=True).clamp_min(1e-30)
        self.target = torch.stack([torch.cat((r['v0'], r['v1'])) for r in rows]).to(d)
        self.last = torch.tensor([r['last'] for r in rows], device=d.device)
        self.actor = torch.tensor([r['actor'] for r in rows], device=d.device)
        self.ply = torch.tensor([r.get('ply', int(r['history']).bit_count()) for r in rows], device=d.device)
        self.reach = d.new_tensor([r.get('teacher_reach', 1.) for r in rows])
        m0, m1 = self.y @ d.T, self.x @ d
        self.support = torch.cat((m0 > 1e-30, m1 > 1e-30), 1)
        joint = (self.x*m0).sum(1, keepdim=True)
        assert bool((joint > 0).all())
        self.posterior = torch.cat((self.x*m0, self.y*m1), 1)/joint/2
        uniform = torch.cat(((m0 > 1e-30)/(m0 > 1e-30).sum(1, keepdim=True),
                             (m1 > 1e-30)/(m1 > 1e-30).sum(1, keepdim=True)), 1)/2
        self.weights = .5*uniform + .5*self.posterior
        held = [int(hashlib.sha256(str(r['history']).encode()).hexdigest()[:8], 16) % 5 == 0 for r in rows]
        self.valid = torch.tensor(np.flatnonzero(held), device=d.device)
        self.train = torch.tensor(np.flatnonzero(~np.asarray(held)), device=d.device)
        assert len(self.train) and len(self.valid)
        assert bool(torch.isfinite(self.target).all())

    @torch.no_grad()
    def metrics(self, net, ids):
        if not len(ids):
            return dict(n=0)
        weighted = []; uniform = []; actor = []; other = []; fit = []
        zero = []; floor = []; h = self.x.shape[1]
        for ix in ids.split(128):
            pred = net.predict(self.last[ix], self.x[ix], self.y[ix], self.actor[ix])
            err = (pred-self.target[ix]).square()
            weighted.append((err*self.posterior[ix]).sum(1))
            uniform.append((err*self.support[ix]).sum(1)/self.support[ix].sum(1))
            fit.append((err*self.weights[ix]).sum(1))
            heads = (err*self.posterior[ix]).view(-1, 2, h).sum(-1)*2
            actor.append(heads.gather(1, self.actor[ix, None]).squeeze(1))
            other.append(heads.gather(1, 1-self.actor[ix, None]).squeeze(1))
            zero.append((self.target[ix]*self.posterior[ix]).sum(1).abs()*2)
            own = torch.where(self.actor[ix,None] == 0, self.x[ix], self.y[ix])
            opponent = torch.where(self.actor[ix,None] == 0, self.y[ix], self.x[ix])
            call = torch.bmm((net.call_utility[self.last[ix]]*net.deal), opponent[:,:,None]).squeeze(-1)
            call = call/(opponent@net.deal.T).clamp_min(1e-30)
            target_actor = torch.where(self.actor[ix,None] == 0, self.target[ix,:h], self.target[ix,h:])
            posterior = own*(opponent@net.deal.T); posterior /= posterior.sum(1,keepdim=True)
            floor.append(((call-target_actor).clamp_min(0)*posterior).sum(1))
        def mean(parts):return float(torch.cat(parts).mean())
        w = torch.cat(weighted); rr = self.reach[ids]
        return dict(n=len(ids), weighted_rmse=mean(weighted)**.5,
            uniform_rmse=mean(uniform)**.5, fit_rmse=mean(fit)**.5,
            actor_rmse=mean(actor)**.5, other_rmse=mean(other)**.5,
            reach_weighted_rmse=float((w*rr).sum()/rr.sum().clamp_min(1e-30))**.5,
            target_zero_sum_max=float(torch.cat(zero).max()),
            actor_call_shortfall_mean=mean(floor))


@torch.no_grad()
def validated_replay(d, rows):
    """Reject invalid historical PBS/targets; never invent a uniform range."""
    retained=[];counts=dict(total=len(rows),empty_range=0,incompatible=0,
        invalid_target=0,incoherent_target=0)
    dd=d.double();zero_errors=[]
    for begin in range(0,len(rows),512):
        rr=rows[begin:begin+512]
        x=torch.stack([r['x'] for r in rr]).to(dd);y=torch.stack([r['y'] for r in rr]).to(dd)
        v=torch.stack([torch.cat((r['v0'],r['v1'])) for r in rr]).to(dd)
        ranges=(torch.isfinite(x).all(1)&torch.isfinite(y).all(1)&
                (x>=0).all(1)&(y>=0).all(1)&(x.sum(1)>0)&(y.sum(1)>0))
        x=x/x.sum(1,keepdim=True).clamp_min(1e-300)
        y=y/y.sum(1,keepdim=True).clamp_min(1e-300)
        a,b=x*(y@dd.T),y*(x@dd);joint=a.sum(1)
        target=torch.isfinite(v).all(1)&(v.abs().amax(1)<=1.001)
        zero=(v*torch.cat((a,b),1)).sum(1).abs()/joint.clamp_min(1e-300)
        good=ranges&(joint>0)&target&(zero<=.001)
        counts['empty_range']+=int((~ranges).sum())
        counts['incompatible']+=int((ranges&(joint<=0)).sum())
        counts['invalid_target']+=int((ranges&(joint>0)&~target).sum())
        counts['incoherent_target']+=int((ranges&(joint>0)&target&(zero>.001)).sum())
        xx,yy=x.float().cpu(),y.float().cpu()
        for j in torch.where(good)[0].cpu().tolist():
            retained.append(dict(rr[j],x=xx[j].clone(),y=yy[j].clone()))
        zero_errors.extend(zero[good].cpu().tolist())
    counts.update(retained=len(retained),zero_sum_max=max(zero_errors,default=0.))
    return retained,counts
