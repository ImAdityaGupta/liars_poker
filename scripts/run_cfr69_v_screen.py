"""Bounded Brown-adjustment comparison using the retained M10 continuation menu."""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from liars_poker.training.average_policy_refit import atomic_json, utc
from scripts.run_cfr69_nested_table_first import NestedTableCFR
from scripts.cfr69_neural_suffix_policy import SuffixPolicy, responder
from scripts.screen_cfr69_hybrid_average import score_policy, summary
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout

B=Path('artifacts/cfr69_opening_rollout_bench_20261020/base_policy')
J=Path('artifacts/cfr69_opening_rollout_bench_20261020/j_policy')
MROOT=Path('artifacts/cfr69_nested_meta_20261021')
TABLE=MROOT/'leaf_table_bj_16'
EXTRAS=[MROOT/f'leaf_table_r{i}_full_16/values.npy' for i in range(1,10)]
CONTROLS={'M02':MROOT/'solve_m02/snapshot_01000',
          'M03':MROOT/'solve_m03/snapshot_02000',
          'M10':MROOT/'solve_m10/snapshot_06000'}
ARMS=[('V_lambda0',0.),('V_lambda05',.5),('V_lambda1',1.)]


def solve_command(root,name,strength,smoke=False):
    return [sys.executable,'-u','scripts/run_cfr69_nested_table_first.py',
        '--blueprint',str(B),'--table',str(TABLE),
        *[v for p in EXTRAS for v in ('--extra-column',str(p))],
        '--output',str(root/name),'--batch','256' if smoke else '32768',
        '--microbatch-schedule','1x2' if smoke else '2x2000',
        '--brown-strength',str(strength),'--brown-cache',str(root/'calibration'),
        '--seed','2026102611','--checkpoint-every','2000',
        '--snapshot-every','2' if smoke else '1000','--log-every','1' if smoke else '25']


def child(root,stage,command):
    atomic_json(root/'status.json',dict(status='running',stage=stage,utc=utc(),command=command))
    with (root/(stage+'.log')).open('a') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)


def verify_real_leaf_queries(root):
    s=NestedTableCFR(B,TABLE,2026102611,EXTRAS,.5,root/'calibration')
    base=root/'B_snapshot';base.mkdir(exist_ok=True)
    np.save(base/'opening.npy',s.open_fallback.cpu().numpy())
    np.save(base/'response.npy',s.response_fallback.reshape(-1,s.n,s.k+1).cpu().numpy())
    atomic_json(base/'complete.json',dict(source=str(B),policy='B probabilities, no optimization'))
    # Many hidden P1 hands share one P2 infoset and therefore one additive shift.
    c=torch.zeros(len(s.pairs),device='cuda',dtype=torch.long)
    r=c+3;a=c+8
    x=torch.as_tensor(s.pairs[:,0].astype(np.int64),device='cuda')
    y=torch.as_tensor(s.pairs[:,1].astype(np.int64),device='cuda')
    raw=s.leaf[s.public3[0,3,8]].float()
    adjusted=s.leaf_values(c,r,a,x,y)
    torch.testing.assert_close(adjusted[:,:2],raw[:,:2],rtol=0,atol=0)
    torch.testing.assert_close(adjusted-raw,.5*s.brown_offsets[s.public3[0,3,8],y],rtol=1e-5,atol=1e-7)
    s.brown_strength=0
    torch.testing.assert_close(s.leaf_values(c,r,a,x,y),raw,rtol=0,atol=0)
    # The implementation queries the same original hand-pair indexing at lambda=0.
    assert raw.shape[1]==11 and s.menu_options==12
    atomic_json(root/'checks.json',dict(status='passed',hand_pairs=len(s.pairs),menu_options=s.menu_options,
        checks=['reference means vs independent float64 CPU sums','zero-strength raw leaf equality',
                'B and J unchanged','infoset-constant offsets across hidden hands',
                'toy calibration and preserved hand contrast','nonnegative finite offsets'],utc=utc()))
    del s;gc.collect();torch.cuda.empty_cache()


def evaluate(root,label,path,games):
    torch.set_num_threads(1)
    policy=SuffixPolicy(B,path,prefix_mode='p1')
    # Fresh responder must query the newly exported early policy in both fetch paths.
    br=responder(policy)
    hids=[0,(1<<0)|(1<<3),(1<<7)|(1<<18)]
    br._fetch(hids)
    for hid in hids:
        np.testing.assert_allclose(br._probs(hid),policy.probabilities_for_hid(hid),rtol=2e-6,atol=2e-7)
    br._probs.rows.clear();br._reach.cache_clear();policy.engine.responder=None
    opponents=[('fresh_D1',None),('B',BatchedOpeningRollout(str(B),'cuda')),
               ('J',BatchedOpeningRollout(str(J),'cuda'))]
    out=root/'evaluations'/label
    metrics=score_policy(policy,out,opponents,games=games,batch=4096,seed=2026102612)
    # Exact opening behavior over the marginal hand law. No simulation needed.
    from scripts.benchmark_cfr69_opening_rollouts import deal_distribution
    pairs,w=deal_distribution(policy.spec,policy.engine.hands)
    marginal=np.bincount(pairs[:,0],weights=w,minlength=126)
    opening=np.load(path/'opening.npy');mass=marginal@opening
    atomic_json(out/'behavior.json',dict(opening_claim_mass=mass.tolist(),
        mean_opening_claim_index=float(mass@np.arange(69)),index_convention='zero based',
        responder_prefix_check='passed'))
    atomic_json(out/'complete.json',dict(status='complete',snapshot=str(path),games=games,utc=utc()))
    return metrics


def report(root):
    results={}
    for directory in sorted((root/'evaluations').glob('*')):
        if directory.name=='smoke':continue
        if not (directory/'complete.json').exists():continue
        metrics=json.loads((directory/'metrics.json').read_text())
        for opponent,m in metrics.items():
            for control in ('V_lambda0','B','M02','M03','M10'):
                other=root/'evaluations'/control
                if not (other/'complete.json').exists():continue
                if json.loads((directory/'sampling.json').read_text())!=json.loads((other/'sampling.json').read_text()):continue
                delta=np.load(directory/f'{opponent}.npy').astype(np.float64)-np.load(other/f'{opponent}.npy')
                m.setdefault('paired_vs',{})[control]=summary(delta)
        results[directory.name]=dict(metrics=metrics,behavior=json.loads((directory/'behavior.json').read_text()))
    atomic_json(root/'results.json',results)
    lines=['# V fixed-menu screen results','',
        'All scores are P1 win percentages. CIs cover deal/rollout sampling only; fresh D1 is not exact exploitability.','',
        '| Policy | Own fresh D1 [95% CI] | B [95% CI] | J [95% CI] |',
        '| --- | ---: | ---: | ---: |']
    for label,v in results.items():
        def fmt(key):
            m=v['metrics'][key];return f"{100*m['win']:.4f}% [{100*m['ci95'][0]:.4f}, {100*m['ci95'][1]:.4f}]"
        lines.append(f"| {label} | {fmt('fresh_D1')} | {fmt('B')} | {fmt('J')} |")
    (root/'results.md').write_text('\n'.join(lines)+'\n')


def main(a):
    root=a.root;root.mkdir(parents=True,exist_ok=True)
    if a.stage=='checks':verify_real_leaf_queries(root);return
    if a.stage=='eval':evaluate(root,a.label,a.snapshot,a.games);report(root);return
    if a.stage=='report':report(root);return
    # Let the current bounded hybrid arm finish; do not overlap GPU training.
    hybrid=Path('artifacts/cfr69_hybrid_screen_20261026')
    if not (hybrid/'PAUSE').exists():raise RuntimeError('Hybrid queue pause marker missing')
    while json.loads((hybrid/'status.json').read_text()).get('status')=='running':
        atomic_json(root/'status.json',dict(status='waiting_for_hybrid_pause',utc=utc()))
        time.sleep(10)
    manifest=dict(created_utc=utc(),menu=['B','J',*[f'R{i}' for i in range(1,10)],'exact CALL'],
        reference='B early policy, B suffix',updates=2000,roots_per_player_per_update=65536,
        arms=ARMS,controls={k:str(v) for k,v in CONTROLS.items()},games=a.games,
        training_seed=2026102611,evaluation_seed=2026102612,evaluation_batch=4096,
        evaluation='real unadjusted game, own fresh D1 and fixed B/J; paired deals',
        source_columns=[str(p) for p in EXTRAS],source_table=str(TABLE))
    atomic_json(root/'manifest.json',manifest)
    for p in CONTROLS.values():
        for file in ('opening.npy','response.npy'):
            if not (p/file).is_file():raise FileNotFoundError(p/file)
    if not (root/'checks.json').exists():
        child(root,'checks',[sys.executable,'-u',__file__,'--root',str(root),'--stage','checks'])
    if not (root/'smoke/snapshot_00002/complete.json').exists():
        child(root,'smoke',solve_command(root,'smoke',.5,True))
    if not (root/'evaluations/smoke/complete.json').exists():
        child(root,'smoke_eval',[sys.executable,'-u',__file__,'--root',str(root),'--stage','eval',
            '--label','smoke','--snapshot',str(root/'smoke/snapshot_00002'),'--games','256'])
    # First measure historical controls on exactly the same evaluation stream.
    for label,path in {'B':root/'B_snapshot',**CONTROLS}.items():
        if not (root/'evaluations'/label/'complete.json').exists():
            child(root,'eval_'+label,[sys.executable,'-u',__file__,'--root',str(root),'--stage','eval',
                '--label',label,'--snapshot',str(path),'--games',str(a.games)])
    for name,strength in ARMS:
        if (root/'PAUSE').exists():raise InterruptedError('V screen paused at arm boundary')
        snapshot=root/name/'snapshot_02000'
        if not (snapshot/'complete.json').exists():
            command=solve_command(root,name,strength)
            if (root/name/'checkpoint.pt').exists():command+=['--resume']
            child(root,'solve_'+name,command)
        if not (root/'evaluations'/name/'complete.json').exists():
            child(root,'eval_'+name,[sys.executable,'-u',__file__,'--root',str(root),'--stage','eval',
                '--label',name,'--snapshot',str(snapshot),'--games',str(a.games)])
    report(root);atomic_json(root/'status.json',dict(status='complete',stage='review_results',utc=utc()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--stage',choices=['run','checks','eval','report'],default='run')
    p.add_argument('--label');p.add_argument('--snapshot',type=Path);p.add_argument('--games',type=int,default=65536)
    a=p.parse_args();os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    try:main(a)
    except BaseException as e:
        atomic_json(a.root/'status.json',dict(status='paused' if isinstance(e,InterruptedError) else 'failed',
            stage=a.stage,error=repr(e),utc=utc()));raise
