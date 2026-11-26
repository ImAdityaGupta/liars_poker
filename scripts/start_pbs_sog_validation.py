"""Wait for authorized graceful pause, preserve results, then run finite gates."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT)
OUT=Path('artifacts/pbs_sog_20261120');OUT.mkdir(parents=True,exist_ok=True)
OLD=Path('artifacts/pbs_repair_20261120')
REPORT=Path('docs/experiments/showdown_rank6/2026-11-20_04-20-00_gsg_handoff_repair.md')

def status(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    (OUT/'validation_status.json').write_text(json.dumps(v,indent=2));print(json.dumps(v),flush=True)

def main(a):
    if a.launch:
        with (OUT/'validation.log').open('a') as f:
            p=subprocess.Popen([sys.executable,'-u',__file__,'--old-pid',str(a.old_pid)],
                stdout=f,stderr=subprocess.STDOUT,start_new_session=True,stdin=subprocess.DEVNULL)
        print(json.dumps({'pid':p.pid}));return
    deadline=time.monotonic()+2400
    while Path(f'/proc/{a.old_pid}').exists():
        stat=Path(f'/proc/{a.old_pid}/stat').read_text().split(') ',1)[1].split()[0]
        if stat=='Z':break  # suspended coordinator has not reaped the exited child
        if time.monotonic()>deadline:raise RuntimeError('Graceful pause exceeded 40 minutes; not launching overlapping work')
        status(stage='waiting_for_saved_game',old_pid=a.old_pid);time.sleep(15)
    scores=json.loads((OLD/'scores.json').read_text())
    (OUT/'previous_evaluation_scores.json').write_text(json.dumps(scores,indent=2))
    lines=['','## Paused for SoG-inspired implementation',
        '',time.strftime('%Y-%m-%d %H:%M UTC',time.gmtime())+
        ': worker completed its current game and exited on PAUSE. Coordinator remains suspended. '
        'All scores, prefixes and opening checkpoints retained. No new attack work queued.',
        '', '| Opponent / seat | Trajectories | Defender win rate [95% CI] |','|---|---:|---:|']
    for k,v in scores['scores'].items():
        lo,hi=v['ci95'];lines.append(f"| {k} | {v['n']} | {v['win_percent']:.3f}% [{lo:.3f}, {hi:.3f}] |")
    with REPORT.open('a',encoding='utf8') as f:f.write('\n'.join(lines)+'\n')
    (OLD/'status.json').write_text(json.dumps(dict(kind='paused',reason='User requested SoG implementation',utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))))
    (OLD/'overnight_queue.json').write_text(json.dumps(dict(stage='paused',reason='User requested SoG implementation',coordinator_pid=220711)))
    env=os.environ.copy();env['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    commands=[['-m','pytest','tests/test_pbs_sog.py','-q','--junitxml='+str(OUT/'tests.xml')],
        ['scripts/benchmark_pbs_sog.py','--batches','1','2','4','8','16','32','--lasts','-1','20','40','--updates','32','--compare-leaf']]
    for i,cmd in enumerate(commands):
        status(stage='tests' if i==0 else 'benchmark',command=cmd)
        subprocess.run([sys.executable,'-u',*cmd],env=env,check=True)
    status(stage='complete')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--old-pid',type=int,default=230195)
    try:main(p.parse_args())
    except Exception as exc:status(stage='failed',error=repr(exc));raise
