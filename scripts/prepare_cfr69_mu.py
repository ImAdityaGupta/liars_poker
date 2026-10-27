"""Pin S13500 and export its P1 prefix in the M-compatible format."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from liars_poker.training.frozen_prefix import load_p1_prefix
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout,deal_distribution
from scripts.run_cfr69_nested_table_first import write_json

def prepare(root,hybrid,p2):
    root=Path(root);hybrid=Path(hybrid);p2=Path(p2)
    root.mkdir(parents=True,exist_ok=True)
    files=[hybrid/'p1_tables.pt.zst']+[hybrid/'average_policy'/n for n in ('metadata.json','blobs.npz')]+[p2/n for n in ('p2_first.npy','p2_second_packed.npy')]
    manifest=dict(snapshot=str(hybrid),suffix=str(hybrid/'average_policy'),p2_tables=str(p2),
                  hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    if (root/'frozen_s.json').exists() and json.loads((root/'frozen_s.json').read_text())!=manifest:
        raise ValueError('Frozen S identity changed')
    _,tables=load_p1_prefix(hybrid,'cpu')
    target=root/'seed_s';target.mkdir(exist_ok=True)
    for name,t in zip(('opening','response'),tables):
        x=t.numpy()
        assert np.isfinite(x).all() and x.min()>=0
        np.testing.assert_allclose(x.sum(-1),1,atol=2e-6)
        if (target/(name+'.npy')).exists():np.testing.assert_array_equal(np.load(target/(name+'.npy')),x)
        else:np.save(target/(name+'.npy'),x)
    write_json(target/'complete.json',dict(source=str(hybrid),suffix=manifest['suffix']))
    e=BatchedOpeningRollout(manifest['suffix'],'cuda')
    from liars_poker.serialization import load_policy
    _,spec=load_policy(manifest['suffix']);pairs,weights=deal_distribution(spec,e.hands)
    table=root/'table_metadata';table.mkdir(exist_ok=True)
    np.save(table/'hand_pairs.npy',pairs);np.save(table/'weights.npy',weights)
    np.save(table/'public_indices.npy',np.arange(52394))
    write_json(root/'frozen_s.json',manifest)
    return manifest

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--hybrid',type=Path,required=True);ap.add_argument('--p2',type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(1);prepare(a.root,a.hybrid,a.p2)
