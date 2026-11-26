"""CPU-only reading of saved root rows; no new games, solves or GPU allocation."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
import zstandard as zstd
from liars_poker.core import possible_starting_hands
from liars_poker.env import rules_for_spec
from scripts.pbs55_runtime import SPEC

ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT/'artifacts/pbs_sog_learning_lab_20261121'
OUT=LAB/'opening_rules_20261125'


def root_rows(folder):
    receipt=json.loads((folder/'complete.json').read_text())
    metadata=(folder/'metadata.pt').read_bytes()
    assert hashlib.sha256(metadata).hexdigest()==receipt['metadata_sha256']
    meta=torch.load(folder/'metadata.pt',map_location='cpu',weights_only=False)
    node=meta['index'][0]
    begin=int(meta['offsets'][node]);degree=int(meta['degrees'][node])
    ii=meta['local'][begin:begin+degree].numpy()
    cols=meta['columns'][begin:begin+degree].numpy()
    spec=receipt['arrays']['p0'];dtype=np.dtype(spec['dtype']);h=spec['shape'][-1]
    assert spec['shape'][0]==1
    # Read just the prefix containing the root; the full export was verified at save.
    size=(int(ii.max())+1)*h*dtype.itemsize
    assert size<2**20, 'Unexpected root layout; do not load a multi-GB array'
    with (folder/'p0.zst').open('rb') as f,zstd.ZstdDecompressor().stream_reader(f) as stream:
        raw=stream.read(size)
    assert len(raw)==size
    array=np.frombuffer(raw,dtype=dtype).reshape(-1,h)
    p=np.zeros((h,meta['k']),dtype=float)
    assert np.array_equal(np.sort(cols),np.arange(1,meta['k']+1))
    p[:,cols-1]=array[ii].T
    np.testing.assert_allclose(p.sum(1),1,atol=2e-6)
    return p,dict(source=str(folder),identity=receipt['identity'],
                  root_sha256=hashlib.sha256(raw).hexdigest(),bytes_read=size)


def main():
    torch.set_num_threads(1)
    hands=possible_starting_hands(SPEC)
    counts=np.array([[hand.count(r) for r in range(1,7)] for hand in hands])
    weights=np.array([math.prod(math.comb(4,int(n)) for n in row)/math.comb(24,5) for row in counts])
    assert abs(weights.sum()-1)<1e-12
    rules=rules_for_spec(SPEC)
    kinds=[kind for kind,_ in rules.claims]
    names=['RankHigh','Pair','TwoPair','Trips','FullHouse','Quads']
    labels=[]
    for i,(kind,_) in enumerate(rules.claims):
        req=rules.claim_requirements(i)
        labels.append(f'{req[0][0]} high' if kind=='RankHigh' else ''.join(str(r)*n for r,n in req))
    paths={
        'C1':LAB/'five_search_20261124/openings/opening256k',
        'C2':LAB/'five_search_20261124/openings/opening4ply',
        'C4':LAB/'five_search_20261124/openings/opening4ply_plus1m',
        'Large4k':LAB/'large_opening_20261125/opening_4096',
        'Large8k':LAB/'large_opening_20261125/opening_8192',
        'Refit4k':LAB/'matrix_refit_20261125/refit/opening_4096',
    }
    result=dict(hands=[''.join(map(str,h)) for h in hands],counts=counts.tolist(),
                weights=weights.tolist(),claim_labels=labels,policies={})
    for tag,path in paths.items():
        if not (path/'complete.json').exists():continue
        p,identity=root_rows(path)
        cat=np.stack([p[:,np.array(kinds)==name].sum(1) for name in names],1)
        marginal=weights@p
        curve_path=(LAB/'matrix_refit_20261125/opening_curve_refit.jsonl' if tag=='Refit4k'
                    else LAB/'large_opening_20261125/opening_curve.jsonl')
        if tag in ('Large4k','Large8k','Refit4k'):
            updates=8192 if tag=='Large8k' else 4096
            curve=[json.loads(line) for line in curve_path.read_text().splitlines()]
            telemetry=next(r for r in curve if r['update']==updates)['average']['claim_percent']
            np.testing.assert_allclose(marginal*100,telemetry,atol=2e-5,rtol=1e-6)
            identity['telemetry_max_error_pp']=float(np.max(np.abs(marginal*100-telemetry)))
        def group(mask):
            w=weights[mask];w=w/w.sum()
            pp=p[mask];cc=cat[mask]
            return dict(mass_percent=float(weights[mask].sum()*100),
                        categories=(w@cc*100).tolist(),
                        claims=(w@pp*100).tolist())
        groups={'shape':{},'sixes':{},'rank_count':{}}
        shape=[''.join(map(str,sorted([n for n in row if n],reverse=True))) for row in counts]
        for v in sorted(set(shape)):groups['shape'][v]=group(np.array(shape)==v)
        for n in range(5):groups['sixes'][str(n)]=group(counts[:,5]==n)
        for rank in range(6):
            groups['rank_count'][str(rank+1)]={str(n):group(counts[:,rank]==n) for n in range(5)}
        high=p[:,:6];pair=p[:,6:12]
        def support(q):
            total=float((weights[:,None]*q).sum())
            return {str(n):float((weights[:,None]*q*(counts==n)).sum()/total*100) for n in range(5)}
        examples={hand:dict(categories=(cat[i]*100).tolist(),
                    top=[dict(claim=labels[j],percent=float(p[i,j]*100)) for j in np.argsort(-p[i])[:5]])
                  for i,hand in enumerate(result['hands'])}
        record=dict(identity=identity,categories=(weights@cat*100).tolist(),
                    claims=(marginal*100).tolist(),groups=groups,examples=examples,
                    high_claim_rank_count=support(high),pair_claim_rank_count=support(pair),
                    policy=p.tolist())
        result['policies'][tag]=record
        print(json.dumps(dict(policy=tag,categories=record['categories'],shapes=groups['shape'],
                             sixes={k:v['categories'][0] for k,v in groups['sixes'].items()},
                             high_support=record['high_claim_rank_count'],pair_support=record['pair_claim_rank_count'])),flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT/'analysis.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
