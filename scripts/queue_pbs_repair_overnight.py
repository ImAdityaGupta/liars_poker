"""Finite, resumable evaluation queue after explicit repair correctness gates.

No training, deletion, VM management or old-evaluator resume. A native crash
gets one checkpointed restart; repeated/native and all Python failures stop
visibly. Each child owns its scoring checkpoints. One GPU child at a time.
"""
import argparse,json,os,statistics,subprocess,sys,time,traceback
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT)
OUT=Path('artifacts/pbs_repair_20261120');OUT.mkdir(parents=True,exist_ok=True)
REPORT=Path('docs/experiments/showdown_rank6/2026-11-20_04-20-00_gsg_handoff_repair.md')


def atomic(path,data):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2));temp.replace(path)


def note(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    atomic(OUT/'overnight_queue.json',v);print(json.dumps(v),flush=True)


def a011_summary():
    folder=Path('artifacts/pbs_surrogate_20261120/confirm/refined8_batch8/A011/records')
    values=[]
    for p in folder.glob('p1_*.json'):
        r=json.loads(p.read_text());values.append(r.get('opening_corrected',r['score']+sum(r['controls'])))
    if not values:return None
    m=statistics.mean(values);se=statistics.stdev(values)/len(values)**.5 if len(values)>1 else 0.
    result=dict(scores={'A011 / refined 8-state attack / P1':dict(n=len(values),win_percent=100*m,
                ci95=[100*(m-1.96*se),100*(m+1.96*se)])},
                scope='Unchanged canonical A011 defender. Legal restricted attacker: 8 carried construction states, canonical update budgets, batched model queries. Not full own-D1.')
    fixed_p2=.4794039071997004
    gap=1-m-fixed_p2
    result['restricted_attack_gap']=dict(percent=100*gap,ci95=[100*(gap-1.96*se),100*(gap+1.96*se)],
        p2_reference=fixed_p2,scope='Combines this P1 attack with the separately integrated restricted P2 attack. Not comparable to a certified/full D1 gap.')
    atomic(OUT/'a011_scores.json',result);return result


def append_report(stage):
    value=a011_summary()
    lines=['## Overnight queue','',f'Latest completed phase: `{stage}`.','']
    if value:
        lines.extend([value['scope'],'','| Evaluation | Trajectories | P1 wins [95% CI] |','|---|---:|---:|'])
        for key,v in value['scores'].items():
            lo,hi=v['ci95'];lines.append(f"| {key} | {v['n']} | {v['win_percent']:.2f}% [{lo:.2f}, {hi:.2f}] |")
        gap=value['restricted_attack_gap'];lo,hi=gap['ci95']
        lines.extend(['',f"With the earlier restricted P2 score of 47.9404%, this pair of attacks gives a **{gap['percent']:.2f} pp** gap [{lo:.2f}, {hi:.2f}]. This is a restricted-attack score, not full D1 exploitability."])
    content=REPORT.read_text(encoding='utf8').split('<!-- overnight-queue -->')[0]
    REPORT.write_text(content+'\n<!-- overnight-queue -->\n\n'+'\n'.join(lines)+'\n',encoding='utf8')


def child(cmd,label):
    note(stage=label,command=cmd)
    for attempt in range(2):
        if (OUT/'PAUSE').exists():raise RuntimeError('Explicit study PAUSE marker exists')
        with (OUT/(label+'.log')).open('a') as f:
            env=os.environ.copy();env['PYTHONFAULTHANDLER']='1'
            process=subprocess.Popen([sys.executable,'-u',*cmd],stdout=f,stderr=subprocess.STDOUT,env=env)
            note(stage=label,pid=process.pid,command=cmd,attempt=attempt)
            while process.poll() is None:
                if label=='a011_refined8':a011_summary()
                time.sleep(15)
            code=process.returncode
        if code==0:break
        # SIGSEGV/SIGABRT may invalidate CUDA state; retry only in a fresh
        # process using saved records/RNGs. Never retry OOM/assertion errors or
        # skip the failing trajectory, and never loop indefinitely.
        if code in (-11,-6) and attempt==0:
            note(stage='native_restart',phase=label,returncode=code,
                 reason='One restart from saved progress; same recipe and trajectories')
            continue
        raise RuntimeError(f'{label} failed: exit {code}; saved progress retained')
    append_report(label)


def main(a):
    gate=json.loads((OUT/'gate_queue.json').read_text())
    assert gate['stage']=='gates_complete',gate
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            cmd=p.read_bytes()
            if b'/python' in cmd and any(x in cmd for x in (b'run_pbs_repair_diagnostic.py',b'run_pbs_repair_campaign.py',b'probe_pbs_repair_opening.py',b'run_pbs_surrogate_confirmation.py')):
                raise RuntimeError('Another active GPU study process exists: '+p.parts[-2])
        except FileNotFoundError:pass
    base=['scripts/run_pbs_repair_campaign.py','--name',a.name,'--games','64','--updates',str(a.updates),
          '--opening-updates',str(a.opening_updates),'--chunk',str(a.chunk),'--support',a.support]
    child(base+['--score-limit','16'],'candidate16')
    child(['scripts/run_pbs_prefix_control.py','--extend-only','--tags','A011','--start','8','--stop','16'],'a011_additional_prefix_controls')
    child(['scripts/extract_pbs_attacker_beliefs.py','--start','8','--out',str(OUT/'a011_beliefs')],'a011_construction_states')
    child(['scripts/run_pbs_surrogate_confirmation.py','--tags','A011','--attacker','refined8','--query-batch','8',
           '--beliefs-dir',str(OUT/'a011_beliefs'),'--start','8','--stop','64','--seats','0'],'a011_refined8')
    child(base+['--score-limit','32'],'candidate32')
    # A clearly failing candidate does not warrant doubling expensive scoring.
    # This is a scheduling rule, not a hypothesis test or a confidence guarantee.
    scores=json.loads((OUT/'scores.json').read_text())['scores']
    p1=[v for k,v in scores.items() if '/ P1' in k and '_SHORT' in k]
    worth_precision=bool(p1) and all(v['ci95'][1]>=40 for v in p1)
    if worth_precision:child(base+['--score-limit','64'],'candidate64')
    else:note(stage='candidate_extension_skipped',reason='At least one restricted attack has P1 upper interval below 40%; retain all 32-score results and 64 prefixes')
    append_report('complete');note(stage='complete',candidate_extended=worth_precision)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--name',default='learned_gsg2048')
    p.add_argument('--updates',type=int,default=2048);p.add_argument('--opening-updates',type=int,default=2048)
    p.add_argument('--chunk',type=int,default=8192);p.add_argument('--support',default='original',choices=['original','full','protect_opponent'])
    a=p.parse_args()
    if a.launch:
        with (OUT/'overnight_coordinator.log').open('a') as f:
            process=subprocess.Popen([sys.executable,'-u',__file__,*[x for x in sys.argv[1:] if x!='--launch']],
                stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        atomic(OUT/'overnight_pid.json',dict(pid=process.pid));print(json.dumps(dict(pid=process.pid)))
    else:
        try:main(a)
        except Exception:note(stage='failed',error=traceback.format_exc());raise
