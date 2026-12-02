"""Read-only, CPU-only comparison of committed opening rows; no new games."""
import io
import json
from math import comb
from pathlib import Path
import numpy as np
import torch
import zstandard as zstd
from scripts.pbs_six_common import ROOT,OUT,atomic,sha
from scripts.review_pbs_final_openings import root_rows,SPEC,LAB
from liars_poker.core import possible_starting_hands

def describe(p,c,w):
    marginal=w@p
    high=p[:,:6].sum(1);pair=p[:,6:12].sum(1)
    groups={name:mask for name,mask in [('has_6',c[:,5]>0),('no_6',c[:,5]==0),
        ('no_pair',c.max(1)==1),('has_pair_or_better',c.max(1)>=2),
        ('two_pairs_or_better',(c>=2).sum(1)>=2),('has_trips_or_quads',c.max(1)>=3)]}
    return dict(claim_percent=(100*marginal).tolist(),high_card_percent=100*w@high,pair_percent=100*w@pair,
        six_high_percent=100*marginal[5],lower_high_percent=100*marginal[:5].sum(),
        entropy_bits=float(w@(-(p*np.log2(np.maximum(p,1e-300))).sum(1))),
        groups={name:dict(deal_percent=100*w[mask].sum(),high_card_percent=100*w[mask]@high[mask]/w[mask].sum(),
            pair_percent=100*w[mask]@pair[mask]/w[mask].sum(),six_high_percent=100*w[mask]@p[mask,5]/w[mask].sum()) for name,mask in groups.items()},
        six_high_holds_six_percent=float(100*np.dot(w*(c[:,5]>0),p[:,5])/marginal[5]),
        pair_claim_support={str(n):float(100*np.sum(w[:,None]*p[:,6:12]*(c==n))/np.dot(w,pair)) for n in range(5)})

def main():
    torch.set_num_threads(1)
    folder=OUT/'production_uniform6_10m_v1'
    manifest=json.loads((folder/'trace.json').read_text())
    checkpoint=folder/manifest['checkpoint'];assert sha(checkpoint)==manifest['checkpoint_sha256']
    with checkpoint.open('rb') as f:
        raw=zstd.ZstdDecompressor().stream_reader(f).read()
    state=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False)
    assert state['iteration']==len(manifest['records'])
    hands=possible_starting_hands(SPEC);c=np.array([[h.count(r) for r in range(1,7)] for h in hands])
    w=np.array([np.prod([comb(4,int(x)) for x in row])/comb(24,5) for row in c])
    policies={}
    for name,field in [('Uniform6 average','sums'),('Uniform6 current','p')]:
        p=state[field][0][0,:69].double().numpy().T.copy()
        assert p.shape==(246,69) and p.min()>=0
        p/=p.sum(1,keepdims=True);policies[name]=p
    for name,path in [('G50',LAB/'matrix_refit_20261125/refit/opening_4096'),
                      ('2x2_50',LAB/'continuation_games_20261126/final/opening')]:
        p,_=root_rows(path);p=p[:,1:];p/=p.sum(1,keepdims=True);policies[name]=p
    result=dict(update=state['iteration'],phase_update=state['iteration']-manifest['records'][-1]['metadata']['stage_start'],
        checkpoint_sha256=sha(checkpoint),method='Exact physical-deal weights, saved root averages; CPU only',
        hands=[''.join(map(str,h)) for h in hands],weights=w.tolist(),
        policies={name:describe(p,c,w) for name,p in policies.items()},
        comparisons={name:dict(hand_weighted_tv_pp=float(50*np.sum(w[:,None]*abs(p-policies['Uniform6 average']))),
            marginal_tv_pp=float(50*np.sum(abs(w@p-w@policies['Uniform6 average'])))) for name,p in policies.items() if name!='Uniform6 average'},
        root_rows={name:p.tolist() for name,p in policies.items()})
    atomic(OUT/'opening_review_432.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('hands','weights','root_rows')},indent=2))

if __name__=='__main__':main()
