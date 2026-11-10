"""Download compact inner-solver evidence and plot restricted-game convergence."""
import json
from pathlib import Path
import subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]


def main():
    opts=['-i',str(Path.home()/'.ssh/arena_key'),'-o','BatchMode=yes','-o','ConnectTimeout=15','-p','29368','root@ssh3.vast.ai']
    code='''
import json,pathlib,numpy as np
r=pathlib.Path('/root/liars_poker/artifacts/showdown_2v5_meta_20261031/inner_backward_20261102')
result={}
for kind in ('full','exact_cfr','warm_cfr'):
 p=r/kind;row={}
 for name in ('summary.json','menu_replay.json','progress.json'):
  if (p/name).exists():row[name]=json.loads((p/name).read_text())
 row['evaluations']={f.parent.name:json.loads(f.read_text()) for f in (p/'evaluations').glob('*/summary.json')}
 if (p/'trace.jsonl').exists():row['trace']=[json.loads(l) for l in (p/'trace.jsonl').read_text().splitlines()]
 result[kind]=row
path=r.parent/'solves/p1_04/updates.jsonl'
if path.exists():
 updates=[json.loads(l) for l in path.read_text().splitlines()]
 result['full']['production_reference']=dict(logged_updates=len(updates),update_seconds=sum(x['seconds'] for x in updates))
base=np.concatenate([np.load(p) for p in sorted((r/'full/evaluations/candidate_p1_04_own_d1').glob('scores_*.npy'))])
for kind,name in [('full','inner_final_own_d1'),('exact_cfr','final_own_d1'),('warm_cfr','final_own_d1')]:
 files=sorted((r/kind/'evaluations'/name).glob('scores_*.npy'))
 if files:
  v=np.concatenate([np.load(p) for p in files]);n=min(len(base),len(v));delta=v[:n]-base[:n]
  half=1.96*delta.std(ddof=1)/np.sqrt(n)
  result[kind]['paired_own_d1_change']=dict(games=n,mean=float(delta.mean()),low=float(delta.mean()-half),high=float(delta.mean()+half))
print(json.dumps(result))
'''
    response=subprocess.run(['ssh',*opts,'/venv/main/bin/python -'],input=code,text=True,capture_output=True,check=True,timeout=60)
    data=json.loads(response.stdout);dest=ROOT/'docs/data/showdown_inner_backward_20261102.json'
    dest.write_text(json.dumps(data,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for name,color,label in [('full','#bf6b37','Best-response averaging'),('exact_cfr','#187b91','Full-tree CFR+ (cold)'),('warm_cfr','#6255a0','Full-tree CFR+ (existing regrets)')]:
        rows=data[name].get('summary.json',{}).get('rows') or [r for r in data[name].get('trace',[]) if r.get('stage')=='gap_check']
        if not rows:continue
        x=np.array([r['elapsed_s']/60 for r in rows]);lo=np.array([r['p1_lower']*100 for r in rows]);hi=np.array([r['p1_upper']*100 for r in rows])
        axes[0].plot(x,lo,color=color,label=label+' lower');axes[0].plot(x,hi,color=color,ls='--',alpha=.8,label=label+' upper')
        axes[1].plot(x,hi-lo,color=color,marker='o',markersize=3,label=label)
    axes[0].axhline(32.6387060651,color='#444',lw=1.4,ls=':',label='Existing candidate lower bound')
    axes[0].set(ylabel='P1 win rate (%)',title='Bounds within the saved six-option game',ylim=(0,100))
    axes[1].set(ylabel='Restricted-game gap (percentage points)',title='Distance between both-seat best-response bounds',yscale='log')
    for ax in axes:
        ax.set_xlabel('Solver time (minutes; excludes initial column loading)');ax.grid(True,which='major',alpha=.3);ax.grid(True,which='minor',alpha=.1);ax.legend(fontsize=8)
    fig.suptitle('2v5: reusing the same continuation tables')
    for ext in ('png','svg'):fig.savefig(ROOT/f'docs/figures/showdown_inner_backward_20261102.{ext}',dpi=180)
    fig,axes=plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
    base=data['full']['evaluations'].get('candidate_p1_04_own_d1')
    labels=['Existing sampled CFR','50 full-tree updates (cold)','20 full-tree updates (warm)']
    direct=[base,data['exact_cfr']['evaluations'].get('final_own_d1'),data['warm_cfr']['evaluations'].get('final_own_d1')]
    menu=[data['exact_cfr'].get('menu_replay.json',{}).get('scores',[None,None])[0],
          data['exact_cfr'].get('menu_replay.json',{}).get('scores',[None,None])[1],
          data['warm_cfr'].get('menu_replay.json',{}).get('scores',[None,None])[1]]
    for ax,rows,title in zip(axes,[direct,menu],['Against its own receding D1','Against its optimized early + private menu']):
        for i,row in enumerate(rows):
            if row is None:continue
            value=row.get('win_rate',row.get('mean'))*100;lo=row['low']*100;hi=row['high']*100
            ax.errorbar(value,i,xerr=[[value-lo],[hi-value]],fmt='o',capsize=4,color=['#444','#187b91','#6255a0'][i])
            ax.annotate(f'{value:.3f}%',(value,i),xytext=(0,10),textcoords='offset points',ha='center',fontsize=9)
        ax.set(yticks=range(3),yticklabels=labels,title=title,xlabel='P1 win rate (%); higher is better',ylim=(2.5,-.5))
        ax.grid(axis='x',alpha=.25);ax.tick_params(axis='y',length=0)
    fig.suptitle('Independent whole-game evaluations: 1,048,576 games per score, 95% CIs')
    for ext in ('png','svg'):fig.savefig(ROOT/f'docs/figures/showdown_inner_backward_fresh_20261102.{ext}',dpi=180)
    print(json.dumps({k:{'evaluations':v['evaluations'],'summary':v.get('summary.json',{}).get('rows',[])[-1:],
                         'menu_replay':v.get('menu_replay.json')} for k,v in data.items()},indent=2))
if __name__=='__main__':main()
