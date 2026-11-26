"""Mirror the tiny dashboard result payload and report to the laptop.

No GPU work, checkpoint downloads or policy data. Stop at the finite target.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen
from scripts.run_pbs_minraise_d1 import ROOT, REPORT, write_report


def figure(summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes=plt.subplots(1,2,figsize=(11,4.4),sharey=True)
    for name,color in [('c4_uniform4_plus1m','#087e79'),('c2_uniform4','#2467ad'),('c1_commit256k','#b86c15'),('c3_later64k','#8e4aa8')]:
        rows=[dict(summary['ordinary_d1'][name],prefix=0)] if name in summary.get('ordinary_d1',{}) else []
        rows+=sorted([r for r in summary.get('panels',[]) if r['candidate']==name],key=lambda r:r['prefix'])
        for seat,ax in enumerate(axes):
            data=[r for r in rows if r['scores'].get(f'P{seat+1}') and r['scores'][f'P{seat+1}']['ci95']]
            x=[r['prefix'] for r in data];scores=[r['scores'][f'P{seat+1}'] for r in data]
            ax.errorbar(x,[v['win_percent'] for v in scores],
                        yerr=[(v['ci95'][1]-v['ci95'][0])/2 for v in scores],
                        label=name.split('_')[0].upper(),color=color,marker='o',capsize=4)
    for seat,ax in enumerate(axes):
        ax.set_title(f'Defender plays P{seat+1}')
        ax.set_xticks([0,1,2],['0: ordinary D1','1 minimum raise','2 minimum raises'])
        ax.set_xlabel('Attacker decisions forced before D1')
        ax.axhline(50,color='#777777',lw=.8,ls='--')
        ax.grid(alpha=.25);ax.minorticks_on();ax.grid(which='minor',alpha=.09)
        ax.legend()
    axes[0].set_ylabel('Defender win rate (%) with 95% sampling CI')
    fig.suptitle('Frozen C4, C2, C1 and C3: minimum-raise prefix attackers')
    fig.tight_layout()
    path=ROOT/'docs/figures/pbs_minraise_d1_20261125.png';path.parent.mkdir(exist_ok=True)
    fig.savefig(path,dpi=150);plt.close(fig)


def main():
    p=argparse.ArgumentParser();p.add_argument('--target',type=int,default=128)
    p.add_argument('--once',action='store_true');p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        folder=ROOT/'artifacts/minraise_deploy_20261125';folder.mkdir(parents=True,exist_ok=True)
        with (folder/'mirror.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u','-m','scripts.watch_pbs_minraise_results',
                '--target',str(a.target)],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        print(json.dumps(dict(pid=child.pid)));return
    until=time.monotonic()+12*3600;seen=None;last_plot=0
    while time.monotonic()<until:
        try:
            with urlopen('http://localhost:18113/api/state',timeout=20) as f:
                data=json.load(f)['minraise']
            summary=data.get('summary',{});status=data.get('status',{})
            expected={(name,n) for name in ('c4_uniform4_plus1m','c2_uniform4','c1_commit256k','c3_later64k') for n in (1,2)}
            finished={(r['candidate'],r['prefix']) for r in summary.get('panels',[])
                      if all(r['scores'].get(s) and r['scores'][s]['n']>=a.target for s in ('P1','P2'))}
            complete=status.get('stage')=='complete' and expected<=finished
            if summary.get('utc') and summary['utc']!=seen:
                write_report(summary['panels'],summary['ordinary_d1'])
                path=ROOT/'docs/data/pbs_minraise_d1_20261125.json'
                path.parent.mkdir(exist_ok=True);tmp=path.with_suffix('.tmp')
                tmp.write_text(json.dumps(data,indent=2),encoding='utf8');tmp.replace(path)
                if time.monotonic()-last_plot>240 or complete or a.once:
                    figure(summary);last_plot=time.monotonic()
                seen=summary['utc'];print(json.dumps(status),flush=True)
            if complete or a.once: return
        except (OSError,ValueError,KeyError) as error:
            print(type(error).__name__+': '+str(error),flush=True)
            if a.once: raise
        time.sleep(45)


if __name__=='__main__': main()
