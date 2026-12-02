"""CPU-only trace audit: first-response averages and root oscillations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')


def main(folder, output):
    import numpy as np
    import torch
    import zstandard as zstd
    torch.set_num_threads(1)
    begun=time.perf_counter()
    manifest=json.loads((folder/'trace.json').read_text())
    env=torch.load(folder/'environment.pt',map_location='cpu',weights_only=True)
    d=env['d'].double().numpy();d/=d.sum();w=d.sum(1)
    h=len(d);k=69
    logs=[json.loads(line) for line in (folder/'training.jsonl').read_text().splitlines() if line.strip()]
    by_update={r['update']:r for r in logs}
    diffs=sorted([(u,by_update[u]['current']['categories']['RankHigh']-by_update[u-1]['current']['categories']['RankHigh'])
                  for u in by_update if u>250 and u-1 in by_update],key=lambda x:x[1],reverse=True)
    jumps=[]
    for u,delta in diffs:
        if delta<.4 or len(jumps)>=5:break
        if all(abs(u-prev)>35 for prev in jumps):jumps.append(u)
    jumps.sort()
    wanted=set()
    for j in jumps:wanted.update(range(max(0,j-12),j+14))
    snapshots={};history=[];sum0=np.zeros((k,h));sum1=None;total=0.;average_start=None
    offsets=[k*c-c*(c-1)//2 for c in range(k)]
    labels=['high'+str(i) for i in range(1,7)]+['pair'+str(i) for i in range(1,7)]
    def responses(p0,p1):
        out=[]
        posterior=p0[:12]@d
        for c in range(12):
            q=p1[offsets[c]:offsets[c]+k-c]
            weights=posterior[c];mass=weights.sum();weights=weights/mass
            marginal=q@weights*100
            cols=[0]+list(range(c+2,k+1))
            high=sum(v for col,v in zip(cols,marginal) if 1<=col<=6)
            pair=sum(v for col,v in zip(cols,marginal) if 7<=col<=12)
            out.append(dict(claim=labels[c],reach_percent=float(100*mass),call=float(marginal[0]),
                            high=float(high),pair=float(pair),higher=float(100-marginal[0]-high-pair),
                            marginal=marginal.tolist()))
        return out
    codec=zstd.ZstdDecompressor()
    with (folder/'upper.trace').open('rb') as f:
        for i,rec in enumerate(manifest['records']):
            f.seek(rec['offset']);blob=f.read(rec['bytes'])
            assert hashlib.sha256(blob).hexdigest()==rec['sha256']
            raw=codec.decompress(blob);n=struct.unpack('<Q',raw[:8])[0]
            header=json.loads(raw[8:8+n]);offset=8+n;arrays=[]
            for shape in header['shapes']:
                count=int(np.prod(shape));arrays.append(np.frombuffer(raw,np.float32,count=count,offset=offset).reshape(shape))
                offset+=4*count
            p0,p1=arrays[:2]
            if sum1 is None:sum1=np.zeros_like(p1,dtype=np.float64)
            window=header['metadata'].get('average_start',header['metadata'].get('stage_start',0))
            if window!=average_start:
                sum0.fill(0);sum1.fill(0);total=0.;average_start=window
            weight=i-average_start+1
            sum0+=weight*p0;sum1+=weight*p1;total+=weight
            if i in wanted:snapshots[i]=(p0.copy(),p1.copy())
            if (i+1)%16==0 or i==len(manifest['records'])-1 or i in wanted:
                avg0=sum0/total;avg1=sum1/total
                current=responses(p0,p1);average=responses(avg0,avg1)
                history.append(dict(update=i+1,current_update=i,average_start=average_start,average=average,current=current))
            if (i+1)%500==0:print(json.dumps(dict(read=i+1,seconds=time.perf_counter()-begun)),flush=True)
    hand_counts=env.get('hand_counts')
    if hand_counts is not None:counts=hand_counts.cpu().numpy().astype(int)
    else:
        from liars_poker.core import possible_starting_hands
        from scripts.pbs55_runtime import SPEC
        counts=np.array([[hh.count(r) for r in range(1,7)] for hh in possible_starting_hands(SPEC)])
    hands=[''.join(str(r+1)*int(n) for r,n in enumerate(row)) for row in counts]
    events=[]
    for j in jumps:
        before,p2before=snapshots[j-1];after,p2after=snapshots[j]
        delta=w*(after[:6].sum(0)-before[:6].sum(0))*100
        top=np.argsort(-delta)[:6]
        def top_actions(p,hi):
            return [dict(claim=labels[a] if a<12 else str(a),probability=float(p[a,hi])) for a in np.argsort(-p[:,hi])[:5]]
        allzero_before=np.max(abs(before-1/k),axis=0)<1e-6
        allzero_after=np.max(abs(after-1/k),axis=0)<1e-6
        events.append(dict(update=j,high_jump_pp=float(delta.sum()),
            action_delta_pp=(100*((after-before)@w)).tolist(),
            uniform_root_deal_percent_before=float(100*w[allzero_before].sum()),
            uniform_root_deal_percent_after=float(100*w[allzero_after].sum()),
            contributors=[dict(hand=hands[hi],deal_percent=float(100*w[hi]),high_jump_contribution_pp=float(delta[hi]),
                               before=top_actions(before,hi),after=top_actions(after,hi)) for hi in top],
            response_call_before=responses(before,p2before),response_call_after=responses(after,p2after)))
    # Validate reconstructed averages against production telemetry, with small fp32 accumulation tolerance.
    last=min(len(manifest['records']),max(by_update));logged=by_update.get(len(manifest['records']))
    error=None
    if logged:error=float(np.max(abs(sum0@w/total*100-np.array(logged['average']['claim_percent']))))
    # Immutable publications: report physical storage using unique inode counting separately.
    publications=[]
    for policy in sorted(folder.glob('policy_*')):
        if not (policy/'policy.json').exists():continue
        pm=json.loads((policy/'policy.json').read_text())
        tm=json.loads((policy/'trace.json').read_text())
        local=sum(p.stat().st_size for p in policy.rglob('*') if p.is_file() and p.name not in ('upper.trace','environment.pt'))
        publications.append(dict(name=policy.name,updates=pm['updates'],early_pages=len(pm.get('early',{})),
            cached_partitions=len(pm.get('pages',{})),unique_metadata_and_early_gib=local/2**30,
            trace_prefix_gib=tm['committed_bytes']/2**30))
    out=dict(source_updates=len(manifest['records']),seconds=time.perf_counter()-begun,
             average_validation_max_pp=error,history=history,jumps=events,publications=publications,
             definitions='average: exact linear average at update; current: beginning of update (one earlier). P2 responses conditional on the corresponding P1 opening, with joint-deal blockers.')
    output.write_text(json.dumps(out))
    print(json.dumps({key:out[key] for key in ('source_updates','seconds','average_validation_max_pp','publications')},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();main(a.folder,a.output)
