"""Small local report mirror; no GPU work and no remote mutations."""
import argparse
import json
from pathlib import Path
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'docs/experiments/showdown_rank6/2026-11-26_15-35-00_uniform_four_ply_m_structure.md'
MARKER='<!-- LIVE_M_STRUCTURE -->'


def score(s):
    if not s:return 'pending'
    ci=s.get('ci95')
    return f"{s['win_percent']:.3f}"+(f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ' [CI pending]')


def update():
    with urllib.request.urlopen('http://localhost:18113/api/mstudy',timeout=15) as response:d=json.load(response)
    target=ROOT/'docs/data/pbs_m_structure_20261126.json'
    tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2),encoding='utf8');tmp.replace(target)
    lines=['## Live study results','',f"Last mirrored: {d['utc']}. Stage: **{d['status'].get('stage','waiting')}**.",
        '',d.get('queue',{}).get('note',''),'',
        '| Model | Selected fit update | Expanded RMSE | Frontier RMSE | Historical RMSE |',
        '|---|---:|---:|---:|---:|']
    for name,v in d.get('fit',{}).items():
        best=v['best'];m=best['metrics']
        lines.append(f"| {name} | {best['step']:,} | {m['expanded']['fit_rmse']:.4f} | {m['frontier']['fit_rmse']:.4f} | {m['historical']['fit_rmse']:.4f} |")
    lines+=['','Actual defender win percentages, with nominal 95% CIs. Initial small panels are exploratory.','',
        '| Model / attacker | Games P1 / P2 | P1 win % [CI] | P2 win % [CI] | Gap pp [CI] |',
        '|---|---:|---:|---:|---:|']
    for v in d.get('scores',[]):
        scores=v['scores'];ci=v.get('gap_ci');gap=f"{v['gap']:.3f}"
        if ci:gap+=f' [{ci[0]:.3f}, {ci[1]:.3f}]'
        lines.append(f"| {v['arm']} / N={v['prefix']} | {scores.get('P1',{}).get('n',0)} / {scores.get('P2',{}).get('n',0)} | {score(scores.get('P1'))} | {score(scores.get('P2'))} | {gap} |")
    if not d.get('scores'):lines.append('| Policy evaluation has not started | — | — | — | — |')
    text=REPORT.read_text(encoding='utf8').split(MARKER)[0].rstrip()+'\n\n'+MARKER+'\n\n'+'\n'.join(lines)+'\n'
    tmp=REPORT.with_suffix('.tmp');tmp.write_text(text,encoding='utf8');tmp.replace(REPORT)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        import os,subprocess,sys
        with (ROOT/'artifacts/m_structure_report.log').open('a') as log:
            proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--watch'],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=log,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0,
                start_new_session=os.name!='nt')
        print(proc.pid);raise SystemExit
    while True:
        try:update()
        except Exception as e:
            print(type(e).__name__,str(e),flush=True)
            if not a.watch:raise
        if not a.watch:break
        time.sleep(45)
