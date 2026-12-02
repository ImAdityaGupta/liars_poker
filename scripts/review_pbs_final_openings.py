"""CPU-only opening audit: read just the root rows from saved compressed policies."""
import hashlib
import io
import json
from math import comb
from pathlib import Path
import numpy as np
import torch
import zstandard as zstd
from liars_poker.core import GameSpec, possible_starting_hands
from liars_poker.env import rules_for_spec

ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT/'artifacts/pbs_sog_learning_lab_20261121'
SPEC=GameSpec(6,4,5,('RankHigh','Pair','TwoPair','Trips','FullHouse','Quads'),True)


def root_rows(folder):
    receipt=json.loads((folder/'complete.json').read_text())
    raw=(folder/'metadata.pt').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==receipt['metadata_sha256']
    meta=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False)
    n=meta['index'][0];start=int(meta['offsets'][n]);degree=int(meta['degrees'][n])
    ids=meta['local'][start:start+degree].numpy()
    cols=meta['columns'][start:start+degree].numpy()
    spec=receipt['arrays']['p0'];h=spec['shape'][-1]
    assert ids.min()==0 and ids.max()<1000 and spec['shape'][0]==1
    length=(int(ids.max())+1)*h*np.dtype(spec['dtype']).itemsize
    with (folder/'p0.zst').open('rb') as f:
        with zstd.ZstdDecompressor().stream_reader(f) as r:
            buf=bytearray()
            while len(buf)<length:
                chunk=r.read(length-len(buf));assert chunk
                buf.extend(chunk)
    p=np.zeros((h,70),np.float64)
    p[:,cols]=np.frombuffer(buf,dtype=spec['dtype']).reshape(-1,h)[ids].T
    assert np.max(np.abs(p.sum(1)-1))<3e-5 and p.min()>=0
    return p,receipt['metrics']


def main():
    torch.set_num_threads(1)
    hands=possible_starting_hands(SPEC)
    c=np.array([[h.count(r) for r in range(1,7)] for h in hands])
    w=np.array([np.prod([comb(4,int(x)) for x in row])/comb(24,5) for row in c])
    assert len(c)==246 and abs(w.sum()-1)<1e-12
    rules=rules_for_spec(SPEC);kinds=[k for k,_ in rules.claims]
    assert kinds[:6]==['RankHigh']*6 and kinds[6:12]==['Pair']*6
    paths={'G0_G50':LAB/'matrix_refit_20261125/refit/opening_4096',
           '2x2_50':LAB/'continuation_games_20261126/final/opening'}
    rows={};policies={}
    for name,path in paths.items():
        p,metrics=root_rows(path);policies[name]=p
        hc=p[:,1:7].sum(1);pair=p[:,7:13].sum(1)
        groups={'has_6':c[:,5]>0,'no_6':c[:,5]==0,
                'no_pair':c.max(1)==1,'has_pair_or_better':c.max(1)>=2,
                'two_pairs_or_better':(c>=2).sum(1)>=2,'has_trips_or_quads':c.max(1)>=3}
        summary={}
        for key,mask in groups.items():
            mass=w[mask].sum()
            summary[key]=dict(deal_percent=100*mass,
                high_card_percent=100*np.dot(w[mask],hc[mask])/mass,
                six_high_percent=100*np.dot(w[mask],p[mask,6])/mass,
                pair_percent=100*np.dot(w[mask],pair[mask])/mass)
        marginal=w@p
        rows[name]=dict(claim_percent=(100*marginal[1:]).tolist(),
            high_card_percent=100*np.dot(w,hc),pair_percent=100*np.dot(w,pair),groups=summary,
            six_high_holds_six_percent=100*np.dot(w*(c[:,5]>0),p[:,6])/marginal[6],
            pair_claim_support={str(n):float(100*np.sum(w[:,None]*p[:,7:13]*(c==n))/np.dot(w,pair)) for n in range(5)},
            metrics=metrics)
    a,b=policies.values()
    result=dict(policies=rows,hand_weighted_tv_pp=float(50*np.sum(w[:,None]*abs(a-b))),
        marginal_tv_pp=float(50*np.sum(abs(w@a-w@b))),
        method='Saved root probabilities, exact physical-deal weights; CPU only; no new games or solve',
        prior_claim_truth={str(total):dict(any_given_rank=1-comb(20,total)/comb(24,total),
            pair_given_rank=1-(comb(20,total)+4*comb(20,total-1))/comb(24,total)) for total in (8,10)})
    out=LAB/'continuation_games_20261126/final_checks/opening_review_20261128.json'
    out.write_text(json.dumps(result,indent=2))
    print(json.dumps({**result,'policies':{n:{k:v for k,v in r.items() if k not in ('metrics','claim_percent')} for n,r in rows.items()}},indent=2))


if __name__=='__main__':main()
