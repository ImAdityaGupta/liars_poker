"""Persistent fixed-policy matchup queue. No training or best responders."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import gc
import hashlib
import itertools
import json
import math
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import time
import traceback
import numpy as np
import torch
import zstandard as zstd
from scripts.control_pbs_frozen_matrix import ROOT,LAB,OUT
from scripts.control_pbs_leaf_study import atomic,utc
from scripts.pbs_match_policies import Policies,SPEC,sha
from scripts.pbs_frozen_matches import evaluate,prepare_openings
from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls

CANDIDATES=['C2','C4','G100','G50']
PAIRS=[(p,'H152') for p in CANDIDATES]+list(itertools.combinations(CANDIDATES,2))+[(p,'A011') for p in CANDIDATES]
MILESTONES=[16,32,64,128,256,512,1024,2048]
CONTEXT={}
POOLS={}


def read(path):
    try:return json.loads(Path(path).read_text())
    except FileNotFoundError:return {}


def event(**kw):
    row=dict(utc=utc(),**CONTEXT);row.update(kw);atomic(OUT/'status.json',row)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)


def manifest():
    policies={}
    for name,s in SPEC.items():
        policies[name]={**{k:str(v) if isinstance(v,Path) else v for k,v in s.items()},
            'receipt':read(s['opening']/'complete.json'),'matrix_sha256':sha(s['matrix']),
            'gadget_reference_fraction':.5 if name=='G50' else 0.}
        assert policies[name]['receipt'],name
    historical=ROOT/'artifacts/pbs_pairwise_matrix_20261113'
    policies['A011']=read(historical/'canonical_panel.json')['policies']['A011']
    assert sha(historical/'models/A011.pt')==policies['A011']['sha256']
    private=ROOT/'artifacts/pbs_matrix_extension_20261116/private_source/matrix_legacy'
    legacy={name:sha(private/name) for name in ['run_pbs_pairwise_matrix.py','pbs_broad_avg.py',
        'pbs_strong_search.py','pbs_seat_search.py','pbs_fixed_seat.py','pbs_representation_runtime.py']}
    ref=ROOT/'artifacts/reference_hybrid152k/average_policy'
    policies['H152']={str(p.relative_to(ref)):sha(p) for p in ref.rglob('*') if p.is_file()}
    files=['pbs_frozen_matches.py','pbs_match_policies.py','run_pbs_frozen_matrix.py',
        'pbs_regularized_gadget.py','pbs_sog_committed.py','pbs_sog.py','pbs_sog_fast_choice.py',
        'pbs_sog_explicit_choice.py','pbs_large_search.py','pbs_large_choice.py','pbs_large_tree.py',
        'pbs_pairwise_search_eval.py','pbs_hybrid_rollout_controls.py','pbs_match_controls.py']
    result=dict(version=1,policies=policies,legacy_code=legacy,
        code={n:sha(ROOT/'scripts'/n) for n in files},pairs=PAIRS,
        estimator='Exact private hands; 1024 independent H152 rollout action controls; coefficient one',
        diagnostic_control=256,sampling='Independent public paths and private linear A011 iterates; no exposed seeds',
        target_half_width_pp=dict(balanced=.5,individual=.75),maximum_per_seat=2048,
        sequence='16,32,64,128,256,512,1024,2048; each pair stops after >=256 when both precision targets are met')
    prior=read(OUT/'manifest.json')
    if prior:assert prior==json.loads(json.dumps(result)),'Frozen matrix recipe changed'
    else:atomic(OUT/'manifest.json',result)
    return result


def path(pair,seat,index):return OUT/'matches'/('__'.join(pair))/'records'/f'p{seat+1}_{index:07d}.json'


def task(pair,seat,index):
    pair_id=PAIRS.index(tuple(pair))
    return dict(left=pair[0],right=pair[1],seat=seat,index=index,
        seed=2611260000+pair_id*10000019+seat*1000003+index*1009)


def stat(values):
    n=len(values);mean=float(np.mean(values));half=1.96*float(np.std(values,ddof=1))/math.sqrt(n) if n>1 else None
    return dict(n=n,win_percent=100*mean,ci95=None if half is None else [100*(mean-half),100*(mean+half)],
        half_pp=None if half is None else 100*half)


def summary(pair):
    pair=tuple(pair)
    if pair not in POOLS:
        POOLS[pair]=[]
        for seat in (0,1):
            rows=[read(p) for p in sorted((OUT/'matches'/('__'.join(pair))/'records').glob(f'p{seat+1}_*.json'))]
            POOLS[pair].append({r['index']:r for r in rows})
    pools=POOLS[pair]
    complete=[n for n in MILESTONES if all(all(i in p for i in range(n)) for p in pools)]
    n=max(complete,default=0)
    result=dict(left=pair[0],right=pair[1],completed=[len(p) for p in pools],scored_per_seat=n)
    if n:
        scores=[stat([p[i]['controlled'] for i in range(n)]) for p in pools]
        raw=[stat([p[i]['score'] for i in range(n)]) for p in pools]
        low=[stat([p[i]['score']+p[i]['controls'][0] for i in range(n)]) for p in pools]
        value=sum(s['win_percent'] for s in scores)/2
        half=math.hypot(*[s['half_pp'] for s in scores])/2
        result.update(scores=scores,raw=raw,control256=low,balanced=value,ci95=[value-half,value+half],half_pp=half,
            precision_met=n>=256 and half<=.5 and all(s['half_pp']<=.75 for s in scores))
    return result


def publish():
    rows=[summary(pair) for pair in PAIRS]
    historical=dict(left='A011',right='H152',historical=True,scored_per_seat=384,completed=[384,384],
        scores=[dict(n=384,win_percent=51.936,ci95=[51.565,52.307]),
                dict(n=384,win_percent=49.467,ci95=[49.200,49.734])],
        balanced=50.701,ci95=[50.473,50.930],half_pp=.2285,
        source='2026-11-13_00-44-02_5v5_frozen_pairwise_matrix_and_precision.md; confirmation pool')
    result=dict(utc=utc(),pairs=rows+[historical],status=read(OUT/'status.json'),manifest=read(OUT/'manifest.json'))
    atomic(OUT/'result.json',result)
    return rows


def save(record):
    dest=path((record['left'],record['right']),record['seat'],record['index'])
    assert not dest.exists(),'Refuse to overwrite a completed trajectory'
    atomic(dest,record)
    pair=(record['left'],record['right'])
    if pair in POOLS:POOLS[pair][record['seat']][record['index']]=record
    publish()


def compress(path,value):
    assert shutil.disk_usage(OUT).free>4*2**30,'Less than 4 GiB free; retained progress'
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        with zstd.ZstdCompressor(level=1,threads=2).stream_writer(f) as w:torch.save(value,w)
    tmp.replace(path)
    atomic(path.with_suffix('.json'),dict(sha256=sha(path),bytes=path.stat().st_size,utc=utc()))


def decompress(path):
    import io
    assert sha(path)==read(path.with_suffix('.json'))['sha256']
    # CPU-only, bounded to this cohort; never constructs a full opening population.
    with path.open('rb') as f:
        with zstd.ZstdDecompressor().stream_reader(f) as r:data=io.BytesIO(r.read())
    return torch.load(data,map_location='cpu',weights_only=False)


def cohort(tasks,policies,control,legacy=None,target=None,eligible=None):
    prepared=None
    if legacy is not None:
        digest=hashlib.sha256(json.dumps(tasks,sort_keys=True).encode()).hexdigest()
        folder=OUT/'a011_opening_cache';folder.mkdir(exist_ok=True)
        cached=folder/f'{digest}.pt.zst'
        if cached.exists():
            event(stage='loading_a011_cohort',trajectories=len(tasks));prepared=decompress(cached)
        else:
            us=np.stack([np.random.default_rng(r['seed']).random((policies.t.shape[-1]+1,2)) for r in tasks])
            prepared=prepare_openings(tasks,us,legacy,policies,event)
            event(stage='saving_a011_cohort',trajectories=len(tasks));compress(cached,prepared)
        # On resume, keep the same seed-to-block mapping for unfinished games.
        missing=[i for i,r in enumerate(tasks) if (target is None or r['index']<target)
            and (eligible is None or (r['left'],r['right']) in eligible)
            and not path((r['left'],r['right']),r['seat'],r['index']).exists()]
        prepared={key:[prepared[key][i] for i in missing] for key in ('blocks','prefixes','seeds')}
        tasks=[tasks[i] for i in missing]
    if not tasks:return
    control_seed=secrets.randbits(62);control.generator.manual_seed(control_seed)
    event(stage='starting_cohort',games=len(tasks),control_seed=control_seed)
    result=evaluate(tasks,policies,policies.d,policies.t,control,
        lambda r:save(dict(**r,control_seed=control_seed)),event,legacy=legacy,prepared=prepared)
    event(stage='cohort_complete',**result);gc.collect();torch.cuda.empty_cache()


def run():
    import fcntl
    lock=(OUT/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest();assert read(OUT/'smoke.json').get('passed'),'Correctness smoke required'
    atomic(OUT/'worker.json',dict(pid=os.getpid(),utc=utc()))
    event(stage='loading_frozen_policies');publish()
    policies=Policies(event)
    control=HybridRolloutControls(policies.hybrid,policies.t,counts=(256,1024),seed=261126,
        inference_rows=65536,action_chunk=256)
    legacy=None
    for target in MILESTONES:
        CONTEXT.update(target=target)
        for pair in PAIRS[:10]:
            info=summary(pair)
            if info.get('precision_met'):continue
            CONTEXT.update(pair=' / '.join(pair))
            for begin in range(0,target,32):
                tasks=[task(pair,s,i) for i in range(begin,min(begin+32,target)) for s in (0,1)
                    if not path(pair,s,i).exists()]
                if tasks:cohort(tasks,policies,control)
        CONTEXT.update(pair='All four candidates / A011')
        eligible=[pair for pair in PAIRS[10:] if not summary(pair).get('precision_met')]
        # Share ONE opening solve across the four opponents and both seats.
        for begin in range(0,target,128):
            # Fixed 128-index pools survive every smaller precision checkpoint.
            tasks=[task(pair,s,i) for pair in PAIRS[10:] for i in range(begin,begin+128) for s in (0,1)]
            if not any(r['index']<target and (r['left'],r['right']) in eligible and
                not path((r['left'],r['right']),r['seat'],r['index']).exists() for r in tasks):continue
            if legacy is None:legacy=policies.legacy()
            cohort(tasks,policies,control,legacy,target=target,eligible=eligible)
        rows=publish()
        event(stage='precision_checkpoint',panels=len(rows),target=target,
            precision_met=sum(bool(r.get('precision_met')) for r in rows))
        if all(r.get('precision_met') for r in rows):break
    event(stage='complete',note='Fixed-N precision targets or 2048/seat ceiling reached; attacker queue stays paused.')
    publish()


def main():
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if a.launch:
        manifest()
        assert read(OUT/'smoke.json').get('passed')
        with (OUT/'worker.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u','-m','scripts.run_pbs_frozen_matrix'],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
        atomic(OUT/'worker.json',dict(pid=child.pid,utc=utc()));print(child.pid)
    else:
        try:run()
        except BaseException:
            event(stage='failed',error=traceback.format_exc());publish();raise


if __name__=='__main__':main()
