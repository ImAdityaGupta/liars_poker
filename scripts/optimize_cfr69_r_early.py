"""Exact early P1 best response to fixed R and one sampled D1 continuation column.

Enumerates chance and both early P2 decisions. Exact for the stored leaf values,
not for the underlying continuation game; independent replay supplies the score.
"""
import argparse
import hashlib
import io
from itertools import combinations
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
import zstandard as zstd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.cfr69_r_policy import RPolicy
from scripts.benchmark_cfr69_opening_rollouts import deal_distribution
from scripts.cfr69_four_storage import save_json,pair_digest


def backward(policy,conditional,second_values):
    """second_values[t,h0] already includes P2 first-raise reach and chance."""
    k,n=policy.k,policy.n
    truth=policy.engine.truth.cpu().numpy()
    first=np.asarray(policy.first,dtype=np.float64)
    opening_values=np.zeros((n,k),np.float64)
    response=np.full((k,k,n),-1,np.int16)
    triples={tuple(t):i for i,t in enumerate(policy.triples)}
    for c in range(k):
        opening_values[:,c]=(conditional*first[c,:,0][None]*np.where(truth[c],1.,-1.)).sum(1)
        for r in range(c+1,k):
            reach=conditional*first[c,:,r+1][None]
            best=(reach*np.where(truth[r],-1.,1.)).sum(1)
            for a in range(r+1,k):
                v=second_values[triples[c,r,a]]
                better=v>best
                response[c,r,better]=a
                best=np.maximum(best,v)
            opening_values[:,c]+=best
    return opening_values.argmax(1).astype(np.int16),response,opening_values


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--blueprint',required=True)
    ap.add_argument('--snapshot',required=True);ap.add_argument('--column',required=True)
    ap.add_argument('--output',required=True)
    args=ap.parse_args();torch.set_num_threads(1)
    start=time.time();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    p=RPolicy(args.blueprint,args.snapshot,group_kernel='native');k,n=p.k,p.n
    pairs,weights=deal_distribution(p.spec,p.engine.hands)
    column=Path(args.column);header=json.loads((column/'header.json').read_text())
    manifest=json.loads((column/'complete.json').read_text())
    if not manifest['complete'] or header['pair_sha256']!=pair_digest(pairs) or header['kind']!='responder':
        raise ValueError('Need the complete matching D1 column')
    source_hashes=header['source']['hashes']
    files=[Path(args.snapshot)/name for name in ('p2_first.npy','p2_second_packed.npy')]
    files += [Path(args.blueprint)/name for name in ('metadata.json','blobs.npz')]
    for path in files:
        if source_hashes.get(str(path))!=hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError('Diagnostic column belongs to a different frozen defender or suffix')
    joint=np.zeros((n,n),np.float64);joint[pairs[:,0],pairs[:,1]]=weights
    prior=joint.sum(1);conditional=joint/prior[:,None]
    cond=torch.as_tensor(conditional,device='cuda',dtype=torch.float64)
    first=torch.as_tensor(np.array(p.first),device='cuda',dtype=torch.float64)
    truth=p.engine.truth
    second=torch.as_tensor(np.array(p.second),device='cuda',dtype=torch.float64)
    offsets=torch.as_tensor(p.offsets[:-1],device='cuda');widths=torch.as_tensor(p.widths,device='cuda')
    triples=torch.as_tensor(p.triples,device='cuda');hands=torch.arange(n,device='cuda')
    total=torch.zeros((len(triples),n),device='cuda',dtype=torch.float64)
    # Contribution when P2 calls P1's second claim.
    for lo in range(0,len(triples),512):
        t=triples[lo:lo+512];c,r,a=t.T
        call=second[offsets[lo:lo+len(t),None]+hands[None]*widths[lo:lo+len(t),None]]
        total[lo:lo+len(t)]=(cond[None]*first[c,:,r+1][:,None,:]*call[:,None,:]*
                                  torch.where(truth[a],1.,-1.)).sum(2)
    publics=np.asarray(list(combinations(range(k),4)),np.int64)
    done=0
    for block in manifest['blocks']:
        payload=(column/block['file']).read_bytes()
        if hashlib.sha256(payload).hexdigest()!=block['sha256']:raise ValueError('Block checksum mismatch')
        with np.load(io.BytesIO(zstd.ZstdDecompressor().decompress(payload))) as data:
            ids=data['public'];root=publics[ids];size=len(root)
            masks=data['masks'];rank=np.zeros(size,np.int64)
            v=np.where(truth[torch.as_tensor(root[:,-1],device='cuda')].cpu().numpy(),-1.,1.).astype(np.float32)
            for h in range(n):
                active=(masks[:,h//64]>>np.uint64(h%64))&np.uint64(1)
                selected=np.flatnonzero(active)
                v[selected,h,:]=data['values'][data['offsets'][selected]+rank[selected]]
                rank+=active.astype(np.int64)
        t=torch.as_tensor(root,device='cuda');c,r,a,b=t.T
        triple=p.lookup3[c,r,a]
        prob=second[offsets[triple,None]+hands[None]*widths[triple,None]+(b-a)[:,None]]
        values=torch.as_tensor(v,device='cuda',dtype=torch.float64)
        weighted=(values*cond[None]*first[c,:,r+1][:,None,:]*prob[:,None,:]).sum(2)
        total.index_add_(0,triple,weighted)
        done+=size
        if done%1024<size:
            save_json(out/'progress.json',dict(status='running',completed=done,total=len(publics),seconds=time.time()-start))
    opening,response,values=backward(p,conditional,total.cpu().numpy())
    np.savez(out/'early_policy.npz',opening=opening,response=response)
    estimated=float((1-np.dot(prior,values.max(1)))/2)
    save_json(out/'optimization.json',dict(method='exact backward induction over fixed sampled column',
              estimated_table_p2_win=estimated,seconds=time.time()-start,roots=done,
              warning='Not the independent whole-game score; continuation Monte Carlo noise remains'))
    save_json(out/'progress.json',dict(status='complete',completed=done,total=len(publics)))


if __name__=='__main__':main()
