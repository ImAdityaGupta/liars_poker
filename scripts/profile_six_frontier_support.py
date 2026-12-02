"""CPU-only support analysis; no ranges or labels are modified."""
from collections import defaultdict
import json
import numpy as np
import torch
from scripts.pbs_six_frontier_study import OUT,atomic
from scripts.label_six_frontier import inputs


def main():
    rows=inputs(OUT/'inputs_expanded.pt');groups=defaultdict(list)
    for r in rows:groups[r['last']].append(r)
    report=[]
    for last,rr in sorted(groups.items()):
        x=torch.stack([r['x'] for r in rr]);y=torch.stack([r['y'] for r in rr])
        h=x.shape[1];nx=(x>0).sum(1);ny=(y>0).sum(1)
        # Batched kernels would need padded variable supports, not just the
        # per-position mean. Report the actual16-PBS padding burden too.
        pairs=[]
        for i in range(0,len(rr),16):
            pairs.extend([int(nx[i:i+16].max()*ny[i:i+16].max())/h**2]*len(rr[i:i+16]))
        report.append(dict(last=last,n=len(rr),mean_x_support=float(nx.float().mean()),
            mean_y_support=float(ny.float().mean()),median_x_support=float(nx.float().median()),
            median_y_support=float(ny.float().median()),
            pair_fraction=float((nx*ny).float().mean()/h**2),
            padded16_pair_fraction=float(np.mean(pairs)),
            counterfactual_rectangular_fraction=float((nx+ny).float().mean()/(2*h))))
    result=dict(claims=report,total=len(rows),hands=h,
        note='Exact zero support only. Full counterfactual hand labels still need off-support evaluation; pair fractions are not runtime speedups.')
    atomic(OUT/'support_profile.json',result)
    print(json.dumps(dict(total=len(rows),mean_pair_fraction=float(np.average(
        [r['pair_fraction'] for r in report],weights=[r['n'] for r in report])),
        mean_padded16_pair_fraction=float(np.average([r['padded16_pair_fraction'] for r in report],
        weights=[r['n'] for r in report])),claims=[r for r in report if r['last'] in (16,28,44,56)]),indent=2))


if __name__=='__main__':main()
