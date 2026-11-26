"""Mirror compact G50 results and keep the experiment write-up current."""
import argparse,json,os
from pathlib import Path
import subprocess,sys,time
from urllib.request import urlopen

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'docs/experiments/showdown_rank6/2026-11-25_23-35-00_gadget_regularization_and_range_conditioned_m.md'
DATA=ROOT/'docs/data/pbs_gadget_regularization_20261125.json'
MARKER='\n<!-- LIVE_GADGET_RESULTS -->\n'

def report(d):
    def cell(v):
        if not v:return 'pending'
        ci=v.get('ci95');return f"{v['win_percent']:.3f}%"+(f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else '')
    lines=['## Live results','',f"Updated {d['utc']}. Stage: **{d['status'].get('stage','pending')}**.",'',
        '| Policy | Attacker prefix N | Games P1/P2 | Tail P1/P2 | Played beyond P1/P2 | P1 win [95% CI] | P2 win [95% CI] | Gap [95% CI], pp |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for p in d['panels']:
        ss=p['scores'];a,b=ss.get('P1'),ss.get('P2');ci=p.get('gap_ci');gap=p.get('gap')
        g='pending' if gap is None else f'{gap:.3f}'+(f' [{ci[0]:.3f}, {ci[1]:.3f}]' if ci else '')
        name=p['name']+(' / exact opening' if p.get('estimator') else ' / action controls')
        tails=p.get('tail_counts',{})
        tail='/'.join(str(tails.get(s,{}).get('tail_n','pending')) for s in ('P1','P2'))
        played='/'.join(str(tails.get(s,{}).get('played_tail_n','pending')) for s in ('P1','P2'))
        lines.append(f"| {name} | {p['prefix']} | {a['n'] if a else 0}/{b['n'] if b else 0} | {tail} | {played} | {cell(a)} | {cell(b)} | {g} |")
    lines+=['','N=0 is ordinary own-D1. N=1/2 forces minimum raises on the first one/two attacker turns. '
            'The opening and M are identical between G50 and G100; only subsequent resolving changes. '
            'Historical 8192 uses original M and more opening updates, so it is not an isolated gadget ablation. '
            'Tail counts include trajectories requiring D1 hypothetical queries outside the opening; played-beyond counts only actual defender paths. '
            'Both count the displayed score pool, which can lag the newest raw games until precision refreshes. '
            'N=1/2 scores have not changed estimator. '
            'Gap intervals combine independent seat variances. No full-game equilibrium certificate is implied.','']
    if d.get('tests'):lines += [f"Correctness gates: **{'passed' if d['tests']['passed'] else 'failed'}**, {d['tests']['test_cases']} cases.",'']
    if d.get('smoke'):
        lines+=['### Full-size handoff timing','', '| Defender | Gadget alpha | History | Seconds | Extra solves |','|---|---:|---:|---:|---:|']
        for r in d['smoke']['reports']:lines.append(f"| P{r['seat']+1} | {r['alpha']} | {r['history']} | {r['seconds']:.2f} | {r['solves']} |")
        lines+=['','Timings include plan construction/export and are individual solves, not batched throughput.','']
    old=REPORT.read_text(encoding='utf8').split(MARKER)[0]
    tmp=REPORT.with_suffix('.tmp');tmp.write_text(old+MARKER+'\n'.join(lines),encoding='utf8');tmp.replace(REPORT)

def main():
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');p.add_argument('--launch',action='store_true');a=p.parse_args()
    folder=ROOT/'artifacts/gadget_regularization_dashboard_20261125';folder.mkdir(exist_ok=True)
    if a.launch:
        with (folder/'watch.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u','-m','scripts.watch_pbs_gadget_results'],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=f,stderr=f,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        print(child.pid);return
    while True:
        try:
            with urlopen('http://localhost:18113/api/gadget',timeout=20) as f:d=json.load(f)
            tmp=DATA.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2),encoding='utf8');tmp.replace(DATA)
            report(d);print(json.dumps(d['status']),flush=True)
            if a.once or d['status'].get('stage') in ('complete','failed'):return
        except (OSError,ValueError,KeyError) as error:
            print(str(error),flush=True)
            if a.once:raise
        time.sleep(45)

if __name__=='__main__':main()
