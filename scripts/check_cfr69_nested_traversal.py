"""Controlled 69-claim scalar checks of batched nested CFR regret updates."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_cfr69_nested_table_first import NestedTableCFR


def truth(s: NestedTableCFR, claim: int, h0: int, h1: int) -> bool:
    return bool(s.engine.truth[claim, h0, h1])


def leaf(s: NestedTableCFR, c: int, r: int, a: int, pair: int) -> np.ndarray:
    return s.leaf[int(s.public3[c, r, a]), pair].float().cpu().numpy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--table", type=Path, required=True)
    args = ap.parse_args()
    s = NestedTableCFR(args.blueprint, args.table, 17)
    pair = len(s.pairs)//2
    h0, h1 = map(int, s.pairs[pair])
    h0t = torch.tensor([h0], device="cuda")
    h1t = torch.tensor([h1], device="cuda")
    s.deals = lambda count: (h0t, h1t)
    s.iteration = 1
    n, k = s.n, s.k
    s.menu_regret[:, 0] = 1
    for c in range(k):
        s.p2_first_regret[c*n+h1, c+2 if c+1<k else 0] = 1
    opening = s.open_fallback[h0].cpu().numpy()
    root = np.zeros(k)
    response_expected = {}
    for c in range(k-1):
        r = c+1
        p = s.response_fallback[int(s.response_public[c,r])*n+h0].cpu().numpy()
        values = np.zeros(k+1)
        values[0] = -1 if truth(s,r,h0,h1) else 1
        for a in range(r+1,k):
            values[a+1] = leaf(s,c,r,a,pair)[0]
        root[c] = np.dot(p,values)
        response_expected[(c,r)] = np.maximum(values-root[c],0)
    root[-1] = 1 if truth(s,k-1,h0,h1) else -1
    mean = float(np.dot(opening,root))
    result = s.p1_batch(1, value_batch=100_000)
    np.testing.assert_allclose(result["mean_p1_value"], mean, atol=2e-5)
    np.testing.assert_allclose(s.open_regret[h0].cpu().numpy(),
                               np.maximum(root-mean,0), atol=2e-5)
    for (c,r), expected in response_expected.items():
        row = int(s.response_public[c,r])*n+h0
        expected[1:r+2] = 0
        np.testing.assert_allclose(s.response_regret[row].cpu().numpy(),
                                   expected, atol=2e-5)
    print("P1 scalar action values and regret increments agree", flush=True)

    s.open_regret.zero_()
    s.open_regret[h0, 0] = 1
    s.p2_first_regret.zero_()
    s.response_regret.zero_()
    s.menu_regret.zero_()
    for r in range(1,k):
        row = int(s.response_public[0,r])*n+h0
        s.response_regret[row, r+2 if r+1<k else 0] = 1
    first_p = s.p2_first_fallback[h1].cpu().numpy()
    values = np.zeros(k+1)
    values[0] = -1 if truth(s,0,h0,h1) else 1
    menu_expected = {}
    for r in range(1,k):
        if r+1==k:
            values[r+1] = 1 if truth(s,r,h0,h1) else -1
        else:
            a=r+1
            lr=leaf(s,0,r,a,pair)
            options=-np.asarray([lr[0],lr[1],1 if truth(s,a,h0,h1) else -1])
            values[r+1]=options.mean()
            menu_expected[(0,r,a)] = np.maximum(options-options.mean(),0)
    mean=float(np.dot(first_p,values))
    result=s.p2_batch(1, value_batch=100_000)
    np.testing.assert_allclose(result["mean_p2_value"], mean, atol=2e-5)
    expected=np.maximum(values-mean,0); expected[1]=0
    np.testing.assert_allclose(s.p2_first_regret[h1].cpu().numpy(),expected,atol=2e-5)
    for (c,r,a), expected in menu_expected.items():
        row=int(s.public3[c,r,a])*n+h1
        np.testing.assert_allclose(s.menu_regret[row].cpu().numpy(),expected,atol=2e-5)
    print("P2 scalar action values and regret increments agree", flush=True)


if __name__ == "__main__":
    main()
