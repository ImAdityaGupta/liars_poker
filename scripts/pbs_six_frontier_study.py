"""Isolated December study: checkpoint-average inputs, no production mutation."""
from pathlib import Path
import json,time,hashlib,os,argparse
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(os.environ.get('PBS_SIX_FRONTIER_OUT',ROOT/'artifacts/pbs_six_frontier_20261201'))
SOURCE=Path(os.environ.get('PBS_SIX_FRONTIER_SOURCE',ROOT/'artifacts/pbs_uniform_six_20261129/production_uniform6_fixed10m_20261130/restart/update_00002580_1796081460544674539'))
def atomic(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(v,allow_nan=False,indent=2));q.replace(p)
def event(**kw):
    kw=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw);atomic(OUT/'status.json',kw)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(kw)+'\n')
    print(json.dumps(kw),flush=True)
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');torch.save(v,q);q.replace(p)
def opening():
    from scripts.pbs_checkpoint_policy import CheckpointOpening
    torch.set_num_threads(4)
    return CheckpointOpening.load(SOURCE,cached_chunks=32)

@torch.no_grad()
def collect(games=8192,per_hand=64,save_groups=4):
    o=opening();d=o.d.numpy().astype(np.float64);marg=d.sum(1);marg/=marg.sum();h=len(d)
    rng=np.random.default_rng(202612010341);records=[];terminal=0;seen=set();began=time.perf_counter()
    # Resume by replaying cheap trajectory randomness; durable outputs are whole groups.
    for group in range((games+per_hand-1)//per_hand):
        seat=group%2;hand=int(rng.choice(h,p=marg));cond=d[hand] if seat==0 else d[:,hand];cond=cond/cond.sum()
        for index in range(min(per_hand,games-group*per_hand)):
            opp=int(rng.choice(h,p=cond));hands=[hand,opp] if seat==0 else [opp,hand]
            history=0;reach=np.ones((2,h),np.float64)
            while o.covers(history):
                p=o.rows(history).numpy();actor=history.bit_count()%2
                prob=p[hands[actor]].astype(np.float64);prob/=prob.sum()
                a=int(rng.choice(len(prob),p=prob))
                if a==0:terminal+=1;break
                reach[actor]*=p[:,a];history|=1<<(a-1)
            else:
                mass=float(np.sum(d*reach[0,:,None]*reach[1,None,:]))
                assert mass>0 and np.isfinite(reach).all()
                key=(history,seat,hand)
                # Count occurrence frequencies separately; unique inputs are histories.
                records.append(dict(history=history,last=history.bit_length()-1,actor=history.bit_count()%2,
                    x=torch.from_numpy((reach[0]/reach[0].sum()).astype(np.float32)),
                    y=torch.from_numpy((reach[1]/reach[1].sum()).astype(np.float32)),
                    reach=mass,condition_seat=seat,condition_hand=hand,group=group,index=index))
                seen.add(history)
        if group%save_groups==save_groups-1 or (group+1)*per_hand>=games:
            save(OUT/'frontiers.pt',records)
            status=dict(stage='collecting_frontiers',games=min((group+1)*per_hand,games),requested=games,
                frontiers=len(records),unique_histories=len(seen),terminal=terminal,seconds=time.perf_counter()-began,
                checkpoint=o.metrics,read_gib=o.read_bytes/2**30,read_chunks=o.read_chunks)
            atomic(OUT/'collection.json',status);event(**status)
    return records

def augment(max_per_claim=96):
    records=torch.load(OUT/'frontiers.pt',weights_only=False);o=opening()
    env=torch.load(SOURCE/o.manifest['environment']['file'],weights_only=True);counts=env['hand_counts'].numpy()
    rng=np.random.default_rng(202612010423);unique={}
    for r in records:unique.setdefault(r['history'],r)
    # A deterministic history split prevents donor leakage into validation.
    splits={h:('valid' if int(hashlib.sha256(str(h).encode()).hexdigest()[:8],16)%5==0 else 'train') for h in unique}
    rows=[];details=[]
    for last in sorted({r['last'] for r in records}):
        for family in ('train','valid'):
            bank=[r for r in unique.values() if r['last']==last and splits[r['history']]==family]
            if not bank:continue
            rng.shuffle(bank);bank=bank[:max_per_claim if family=='train' else max(8,max_per_claim//4)]
            for r in bank:
                q=dict(r,family=family,kind='original',source_history=r['history'],donor_history=r['history'])
                rows.append(q)
            if family=='valid':continue  # primary validation is untouched, actual ranges
            all_donors=[r for r in records if r['last']==last and splits[r['history']]=='train']
            for r in bank:
                donors=[q for q in all_donors if q['history']!=r['history'] and q['condition_seat']==r['condition_seat']]
                if not donors:continue
                distances=np.array([np.abs(counts[q['condition_hand']]-counts[r['condition_hand']]).sum() for q in donors])
                best=np.where(distances==distances.min())[0];q=donors[int(rng.choice(best))]
                for kind in ('pair','x','y'):
                    xx=q['x'] if kind in ('pair','x') else r['x'];yy=q['y'] if kind in ('pair','y') else r['y']
                    if float((xx@o.d*yy).sum())<=1e-20:continue
                    if torch.equal(xx,r['x']) and torch.equal(yy,r['y']):continue
                    rows.append(dict(r,x=xx,y=yy,family='train',kind=kind,source_history=r['history'],
                        donor_history=q['history'],donor_hand_distance=int(distances.min())))
            details.append(dict(last=last,training_histories=len(bank),donor_histories=len({q['history'] for q in all_donors})))
    for i,r in enumerate(rows):
        assert r['last']==unique[r['donor_history']]['last']
        assert splits[r['source_history']]==splits[r['donor_history']]==r['family']
        if r['actor']:r['x'],r['y']=r['y'],r['x']
        r['actor']=0;r['id']=i
    save(OUT/'inputs.pt',rows);atomic(OUT/'inputs.json',dict(rows=len(rows),original=sum(r['kind']=='original' for r in rows),
        train=sum(r['family']=='train' for r in rows),valid=sum(r['family']=='valid' for r in rows),claims=details,
        caveat='Whole-pair swaps across same-claim histories can duplicate another original PBS; retain identity and deduplicate before labeling.'))
    event(stage='inputs_prepared',rows=len(rows),claims=len(details))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['collect','augment']);p.add_argument('--games',type=int,default=8192);p.add_argument('--per-hand',type=int,default=64);p.add_argument('--max-per-claim',type=int,default=96)
    p.add_argument('--collection-tag',default='');p.add_argument('--save-groups',type=int,default=4)
    p.add_argument('--source',type=Path,default=SOURCE);a=p.parse_args()
    if a.source.resolve()!=SOURCE.resolve():
        assert a.collection_tag,'An alternate policy needs a separate output destination'
        SOURCE=a.source
    if a.collection_tag:
        assert a.collection_tag.replace('_','').isalnum()
        OUT=OUT/a.collection_tag;OUT.mkdir(parents=True,exist_ok=True)
    if a.task=='collect':collect(a.games,a.per_hand,a.save_groups)
    else:augment(a.max_per_claim)
