"""CFR+ for the exact one-reply Call-horizon game with a P2 root gadget.

No LP is called here. The reference's exact Call-horizon P2 value is the
root opt-out payoff. P2 may Call or make every legal higher claim after each
P1 raise; P1 then Calls that P2 raise in this local model.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from scripts.solve_cfr69_call_horizon_lp import p2_hand_values


def gadget_bounds(policy: np.ndarray, root: np.ndarray, leaf: np.ndarray,
                  chance: np.ndarray, truth: np.ndarray, last: int,
                  reference: np.ndarray) -> dict:
    """Exact P2 and P1 best-response bounds for the returned average strategies."""
    n = len(policy)
    mass = chance.sum(axis=0)
    conditional = np.divide(chance, mass[None], out=np.zeros_like(chance),
                            where=mass[None] > 0)
    old = p2_hand_values(reference, conditional, truth, last)
    new = p2_hand_values(policy, conditional, truth, last)
    lower = float(mass @ np.minimum(old, new))
    sign = 2. * truth.astype(np.float64) - 1.
    actions = len(policy[0])
    entered = chance * root[:, 0][None, :]
    p1_cf = np.empty((n, actions), np.float64)
    p1_cf[:, 0] = (entered * -sign[last]).sum(axis=1)
    for ai, claim in enumerate(range(last + 1, len(truth)), 1):
        local = leaf[ai, :, 0][None, :] * sign[claim]
        for bi, reply in enumerate(range(last + 1, len(truth)), 1):
            if bi > ai:
                local -= leaf[ai, :, bi][None, :] * sign[reply]
        p1_cf[:, ai] = (entered * local).sum(axis=1)
    upper = float(mass @ (root[:, 1] * old) + p1_cf.max(axis=1).sum())
    old_total = float(mass @ old)
    supported = mass > 0
    return {"reference_value": old_total,
            "p2_best_p1_value": lower,
            "p1_best_p1_value": upper,
            "duality_gap": max(0., upper - lower),
            "weighted_guard_shortfall": max(0., old_total - lower),
            "min_hand_gain": float(np.min((new - old)[supported])),
            "entered_value": float(mass @ new)}


def solve_call_horizon_cfr(chance: np.ndarray, truth: np.ndarray, last: int,
                           reference: np.ndarray, *, iterations: int,
                           device: str = "cpu") -> tuple[np.ndarray, dict]:
    """Return average P1 rows and an exact local-game convergence audit."""
    k, n, n2 = truth.shape
    a = k - last
    if (n != n2 or chance.shape != (n, n) or reference.shape != (n, a)
            or iterations < 1 or not np.isclose(chance.sum(), 1., atol=1e-6)
            or not np.allclose(reference.sum(axis=1), 1., atol=1e-6)):
        raise ValueError("Invalid Call-horizon game")
    if a == 1:
        only = np.ones((n, 1), np.float64)
        return only, {"seconds": 0., "iterations": iterations,
                      "forced_call": True, "duality_gap": 0.}

    mass = chance.sum(axis=0)
    conditional = np.divide(chance, mass[None], out=np.zeros_like(chance),
                            where=mass[None] > 0)
    outside = -p2_hand_values(reference, conditional, truth, last)
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    began = time.perf_counter()
    ch = torch.as_tensor(chance, dtype=torch.float32, device=device)
    hand_mass = ch.sum(dim=0).clamp_min(1e-30)
    signs = torch.as_tensor(2. * truth[last:].astype(np.float32) - 1.,
                            device=device)
    out = torch.as_tensor(outside, dtype=torch.float32, device=device)
    bp = torch.as_tensor(reference, dtype=torch.float32, device=device)
    legal = torch.zeros((a, 1, a), dtype=torch.bool, device=device)
    legal[:, :, 0] = True
    for ai in range(1, a):
        legal[ai, :, ai + 1:] = True
    leaf_fallback = legal.float() / legal.float().sum(dim=2, keepdim=True)
    leaf_fallback = leaf_fallback.expand(a, n, a)
    p = bp.clone()
    q = leaf_fallback.clone()
    g = torch.full((n, 2), .5, device=device)
    rp = torch.zeros_like(p)
    rq = torch.zeros_like(q)
    rg = torch.zeros_like(g)
    # Linear averaging can accumulate O(iterations^2) weight; keep the
    # averages in float64 even though the regret updates use float32.
    ap = torch.zeros_like(p, dtype=torch.float64)
    aq = torch.zeros_like(q, dtype=torch.float64)
    ag = torch.zeros_like(g, dtype=torch.float64)
    aq_reach = torch.zeros((n, 1), dtype=torch.float64, device=device)

    for t in range(1, iterations + 1):
        # u[a, P1 hand, P2 hand] under P2's current leaf response.
        raise_pay = torch.einsum("ayb,bxy->axy", q[:, :, 1:], signs[1:])
        u = q[:, :, 0].unsqueeze(1) * signs - raise_pay
        u[0] = -signs[0]
        p1_cf = torch.einsum("axy,xy,y->xa", u, ch, g[:, 0])

        # P2 leaf regret excludes its own earlier root-entry reach.
        weighted = p.T[:, :, None] * ch[None, :, :]
        p2_call = -torch.einsum("axy,axy->ay", weighted, signs)
        p2_raise = torch.einsum("axy,bxy->ayb", weighted, signs[1:])
        p2_cf = torch.cat((p2_call[:, :, None], p2_raise), dim=2)
        enter = -torch.einsum("xa,axy,xy->y", p, u, ch) / hand_mass
        root_cf = torch.stack((enter, out), dim=1)

        ap += t * p.double()
        ag += t * g.double()
        reach_weight = t * g[:, 0].double()
        aq += reach_weight[None, :, None] * q.double()
        aq_reach += reach_weight[:, None]

        rp = (rp + p1_cf - (p * p1_cf).sum(dim=1, keepdim=True)).clamp_min_(0)
        ps = rp.sum(dim=1, keepdim=True)
        p = torch.where(ps > 1e-30, rp / ps.clamp_min(1e-30), bp)

        rq = (rq + p2_cf - (q * p2_cf).sum(dim=2, keepdim=True)).clamp_min_(0)
        rq *= legal
        qs = rq.sum(dim=2, keepdim=True)
        q = torch.where(qs > 1e-30, rq / qs.clamp_min(1e-30), leaf_fallback)

        rg = (rg + root_cf - (g * root_cf).sum(dim=1, keepdim=True)).clamp_min_(0)
        gs = rg.sum(dim=1, keepdim=True)
        g = torch.where(gs > 1e-30, rg / gs.clamp_min(1e-30), .5)

    total = iterations * (iterations + 1) / 2
    avg_p = (ap / total).cpu().numpy().astype(np.float64)
    avg_g = (ag / total).cpu().numpy().astype(np.float64)
    avg_q = torch.where(aq_reach[None] > 1e-20,
                        aq / aq_reach[None].clamp_min(1e-20),
                        leaf_fallback).cpu().numpy().astype(np.float64)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - began
    if (not np.allclose(avg_p.sum(axis=1), 1., atol=1e-5) or
            not np.allclose(avg_g.sum(axis=1), 1., atol=1e-5) or
            not np.allclose(avg_q.sum(axis=2), 1., atol=1e-5)):
        raise AssertionError("Average CFR+ strategy is not normalized: "
                             f"P1={np.max(np.abs(avg_p.sum(1)-1)):.3g}, "
                             f"root={np.max(np.abs(avg_g.sum(1)-1)):.3g}, "
                             f"leaf={np.max(np.abs(avg_q.sum(2)-1)):.3g}")
    audit = gadget_bounds(avg_p, avg_g, avg_q, chance, truth, last, reference)
    audit.update({"seconds": seconds, "iterations": iterations,
                  "root_entry_probability": float(np.average(
                      avg_g[:, 0], weights=mass)),
                  "policy_tv_from_reference": float(np.average(
                      .5 * np.abs(avg_p - reference).sum(axis=1),
                      weights=chance.sum(axis=1)))})
    return avg_p, audit


def solve_call_horizon_cfr_batch(chances: np.ndarray, truth: np.ndarray,
                                 last: int, references: np.ndarray, *,
                                 iterations: int, device: str = "cuda",
                                 audit: bool = True,
                                 precision: str = "float32") -> tuple[np.ndarray, list[dict]]:
    """Solve independent roots with the same last claim in one CUDA batch.

    The extra leading dimension is public root. Each root keeps its own chance,
    reference, regrets, and strategy averages; there is no cross-root learning.
    """
    k, n, n2 = truth.shape
    a = k - last
    r = len(chances)
    if (precision not in ("float32", "float64") or n != n2 or r < 1
            or chances.shape != (r, n, n)
            or references.shape != (r, n, a) or iterations < 1
            or not np.allclose(chances.sum(axis=(1, 2)), 1., atol=1e-6)
            or not np.allclose(references.sum(axis=2), 1., atol=1e-6)):
        raise ValueError("Invalid batched Call-horizon games")
    if a == 1:
        policies = np.ones((r, n, 1), np.float64)
        audits = [{"seconds": 0., "iterations": iterations,
                   "forced_call": True, "duality_gap": 0.} for _ in range(r)]
        return policies, audits

    masses = chances.sum(axis=1)
    conditional = np.divide(chances, masses[:, None, :],
                            out=np.zeros_like(chances), where=masses[:, None, :] > 0)
    outside = np.stack([-p2_hand_values(references[i], conditional[i], truth, last)
                        for i in range(r)])
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    began = time.perf_counter()
    dtype = torch.float64 if precision == "float64" else torch.float32
    ch = torch.as_tensor(chances, dtype=dtype, device=device)
    hand_mass = ch.sum(dim=1).clamp_min(1e-30)
    signs = torch.as_tensor(2. * truth[last:].astype(np.float64) - 1.,
                            dtype=dtype, device=device)
    out = torch.as_tensor(outside, dtype=dtype, device=device)
    bp = torch.as_tensor(references, dtype=dtype, device=device)
    legal = torch.zeros((a, 1, a), dtype=torch.bool, device=device)
    legal[:, :, 0] = True
    for ai in range(1, a):
        legal[ai, :, ai + 1:] = True
    fallback = (legal.to(dtype) / legal.to(dtype).sum(dim=2, keepdim=True))
    fallback = fallback.expand(r, a, n, a)
    p = bp.clone()
    q = fallback.clone()
    g = torch.full((r, n, 2), .5, dtype=dtype, device=device)
    rp = torch.zeros_like(p)
    rq = torch.zeros_like(q)
    rg = torch.zeros_like(g)
    ap = torch.zeros_like(p, dtype=torch.float64)
    aq = torch.zeros_like(q, dtype=torch.float64)
    ag = torch.zeros_like(g, dtype=torch.float64)
    aq_reach = torch.zeros((r, n, 1), dtype=torch.float64, device=device)

    for t in range(1, iterations + 1):
        raise_pay = torch.einsum("rayb,bxy->raxy", q[:, :, :, 1:], signs[1:])
        u = q[:, :, :, 0].unsqueeze(2) * signs[None] - raise_pay
        u[:, 0] = -signs[0]
        p1_cf = torch.einsum("raxy,rxy,ry->rxa", u, ch, g[:, :, 0])

        weighted = p.transpose(1, 2)[:, :, :, None] * ch[:, None, :, :]
        p2_call = -torch.einsum("raxy,axy->ray", weighted, signs)
        p2_raise = torch.einsum("raxy,bxy->rayb", weighted, signs[1:])
        p2_cf = torch.cat((p2_call[:, :, :, None], p2_raise), dim=3)
        enter = -torch.einsum("rxa,raxy,rxy->ry", p, u, ch) / hand_mass
        root_cf = torch.stack((enter, out), dim=2)

        ap += t * p.double()
        ag += t * g.double()
        reach_weight = t * g[:, :, 0].double()
        aq += reach_weight[:, None, :, None] * q.double()
        aq_reach += reach_weight[:, :, None]

        rp = (rp + p1_cf - (p * p1_cf).sum(dim=2, keepdim=True)).clamp_min_(0)
        ps = rp.sum(dim=2, keepdim=True)
        p = torch.where(ps > 1e-30, rp / ps.clamp_min(1e-30), bp)
        rq = (rq + p2_cf - (q * p2_cf).sum(dim=3, keepdim=True)).clamp_min_(0)
        rq *= legal[None]
        qs = rq.sum(dim=3, keepdim=True)
        q = torch.where(qs > 1e-30, rq / qs.clamp_min(1e-30), fallback)
        rg = (rg + root_cf - (g * root_cf).sum(dim=2, keepdim=True)).clamp_min_(0)
        gs = rg.sum(dim=2, keepdim=True)
        g = torch.where(gs > 1e-30, rg / gs.clamp_min(1e-30), .5)

    total = iterations * (iterations + 1) / 2
    avg_p = (ap / total).cpu().numpy().astype(np.float64)
    avg_g = (ag / total).cpu().numpy().astype(np.float64)
    avg_q = torch.where(aq_reach[:, None] > 1e-20,
                        aq / aq_reach[:, None].clamp_min(1e-20),
                        fallback).cpu().numpy().astype(np.float64)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - began
    if (not np.allclose(avg_p.sum(axis=2), 1., atol=1e-5) or
            not np.allclose(avg_g.sum(axis=2), 1., atol=1e-5) or
            not np.allclose(avg_q.sum(axis=3), 1., atol=1e-5)):
        raise AssertionError("Batched average strategy is not normalized")
    audits = []
    for i in range(r):
        result = (gadget_bounds(avg_p[i], avg_g[i], avg_q[i], chances[i],
                                truth, last, references[i]) if audit else {})
        result.update({"seconds": seconds, "iterations": iterations,
                       "batch_size": r,
                       "precision": precision,
                       "root_entry_probability": float(np.average(
                           avg_g[i, :, 0], weights=masses[i]))})
        audits.append(result)
    return avg_p, audits
