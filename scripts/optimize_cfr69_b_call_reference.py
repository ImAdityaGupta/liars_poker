"""CPU-only early best response to pure B with a private-hand B/CALL menu.

Streams the existing full B column; never maximizes separately by hidden P2
hand. The selected policy is independently replayed to measure its win rate.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
import hashlib
import io
from itertools import combinations
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np
import torch
import zstandard as zstd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout,deal_distribution
from scripts.cfr69_four_storage import save_json,pair_digest
from scripts.optimize_cfr69_r_early import backward
from liars_poker.serialization import load_policy


def menu_values(values,call,reach):
    """All inputs [public, P1 hand, P2 hand]; zero-reach ties choose B."""
    b=(values*reach).sum(axis=-1)
    c=(call*reach).sum(axis=-1)
    choose_call=c>b
    return np.maximum(b,c),choose_call


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='artifacts/cfr69_r_meta_20261024')
    ap.add_argument('--blueprint',default='artifacts/cfr69_opening_rollout_bench_20261020/base_policy')
    ap.add_argument('--snapshot',default='artifacts/cfr69_r_checks_20261024/b_equivalent')
    args=ap.parse_args();torch.set_num_threads(1)
    root=Path(args.root);out=root/'evaluation_b/optimized_early_b_call';out.mkdir(parents=True,exist_ok=True)
    start=time.time()
    if (out/'optimization.json').exists():return
    save_json(out/'progress.json',dict(status='loading',completed=0,total=864501,started=start))
    try:
        # Regression check: per-hidden-hand maximization would incorrectly give 1.
        v=np.array([[[1.,-1.]]]);call=-v;reach=np.array([[[.5,.5]]])
        score,pick=menu_values(v,call,reach)
        assert score.item()==0 and not pick.item()
        score,pick=menu_values(v,call,np.array([[[.1,.9]]]))
        assert np.isclose(score.item(),.8) and pick.item()
        engine=BatchedOpeningRollout(args.blueprint,'cpu');k,n=engine.n_claims,len(engine.hands)
        _,spec=load_policy(args.blueprint)
        pairs,weights=deal_distribution(spec,engine.hands)
        column=root/'column_b/column'
        header=json.loads((column/'header.json').read_text());manifest=json.loads((column/'complete.json').read_text())
        if not manifest['complete'] or header['kind']!='dense' or header['source']['opponent']!='b' or header['pair_sha256']!=pair_digest(pairs):
            raise ValueError('Expected the complete B continuation column')
        for name in ('metadata.json','blobs.npz'):
            path=Path(args.blueprint)/name
            if header['source']['hashes'].get(str(path))!=hashlib.sha256(path.read_bytes()).hexdigest():
                raise ValueError('B source differs from the continuation column')
        snapshot=Path(args.snapshot)
        info=json.loads((snapshot/'complete.json').read_text())
        if not info.get('test_only') or not info.get('test_v2'):
            raise ValueError('This reference requires the validated B-equivalent export')
        first=np.asarray(np.load(snapshot/'p2_first.npy'),dtype=np.float64)
        second=np.load(snapshot/'p2_second_packed.npy',mmap_mode='r')
        triples=np.asarray(list(combinations(range(k),3)),np.int64)
        widths=k-triples[:,-1];offsets=np.r_[0,np.cumsum(widths*n)]
        publics=np.asarray(list(combinations(range(k),4)),np.int64)
        lookup=np.full((k,k,k),-1,np.int32);lookup[tuple(triples.T)]=np.arange(len(triples))
        truth=engine.truth.cpu().numpy()
        joint=np.zeros((n,n),np.float64);joint[pairs[:,0],pairs[:,1]]=weights
        prior=joint.sum(1);conditional=joint/prior[:,None]
        total=np.zeros((len(triples),n),np.float64)
        hand=np.arange(n)
        for lo in range(0,len(triples),512):
            t=triples[lo:lo+512];c,r,a=t.T
            call=second[offsets[lo:lo+len(t),None]+hand[None]*widths[lo:lo+len(t),None]]
            total[lo:lo+len(t)]=(conditional[None]*first[c,:,r+1][:,None,:]*call[:,None,:]*np.where(truth[a],1.,-1.)).sum(2)
        menu=np.lib.format.open_memmap(out/'call_menu.npy',mode='w+',dtype=np.uint8,shape=(len(publics),(n+7)//8))
        done=0;seen=np.zeros(len(publics),bool);call_rows=0
        for block in manifest['blocks']:
            payload=(column/block['file']).read_bytes()
            if hashlib.sha256(payload).hexdigest()!=block['sha256']:raise ValueError('Block checksum mismatch')
            with np.load(io.BytesIO(zstd.ZstdDecompressor().decompress(payload))) as data:
                ids=data['public'];t=publics[ids];size=len(t)
                if seen[ids].any() or ids.tolist()!=block['public']:raise ValueError('Duplicate or mismatched block')
                seen[ids]=True
                values=np.zeros((size,n,n),np.float64)
                values[:,pairs[:,0],pairs[:,1]]=data['values']
            c,r,a,b=t.T;triple=lookup[c,r,a]
            prob=second[offsets[triple,None]+hand[None]*widths[triple,None]+(b-a)[:,None]]
            reach=conditional[None]*first[c,:,r+1][:,None,:]*prob[:,None,:]
            result,pick=menu_values(values,np.where(truth[b],-1.,1.),reach)
            np.add.at(total,triple,result)
            menu[ids]=np.packbits(pick,axis=1,bitorder='little');call_rows+=int(pick.sum())
            done+=size
            if done%2048<size:
                save_json(out/'progress.json',dict(status='running',completed=done,total=len(publics),seconds=time.time()-start))
        if not seen.all():raise ValueError('Incomplete column coverage')
        menu.flush()
        p=SimpleNamespace(k=k,n=n,triples=triples,first=first,engine=engine)
        opening,response,values=backward(p,conditional,total)
        np.savez(out/'early_policy.npz',opening=opening,response=response)
        estimated=float((1-np.dot(prior,values.max(1)))/2)
        save_json(out/'optimization.json',dict(method='exact early backward induction + private-hand B/CALL selection',
                  estimated_table_p2_win=estimated,seconds=time.time()-start,roots=done,
                  selected_call_hand_rows=call_rows,total_hand_rows=len(publics)*n,
                  blueprint=args.blueprint,snapshot=args.snapshot,continuation_menu=['B','CALL'],
                  warning='Independent replay determines the reported score; table Monte Carlo noise remains'))
        save_json(out/'progress.json',dict(status='complete',completed=done,total=len(publics),seconds=time.time()-start))
        print(json.dumps(dict(estimated_table_p2_win=estimated,seconds=time.time()-start)),flush=True)
    except BaseException as exc:
        save_json(out/'progress.json',dict(status='failed',error=str(exc),seconds=time.time()-start))
        raise


if __name__=='__main__':main()
