"""Snapshot the frozen panel and produce compact scores, precision and plots."""
import argparse,concurrent.futures,gzip,json,math,time,urllib.request
from pathlib import Path


def fetch(arm,port,out):
    request=urllib.request.Request(f'http://localhost:{port}/data',headers={'Accept-Encoding':'gzip'})
    with urllib.request.urlopen(request,timeout=90) as response:
        payload=response.read()
        if response.headers.get('Content-Encoding')=='gzip':payload=gzip.decompress(payload)
    data=json.loads(payload)
    (out/f'{arm}_dashboard.json.gz').write_bytes(gzip.compress(payload))
    return arm,data


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.cached:
        data={arm:json.loads(gzip.decompress((out/f'{arm}_dashboard.json.gz').read_bytes())) for arm in ('A','B')}
    else:
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            data=dict(pool.map(lambda p:fetch(*p,out),[('A',18805),('B',18810)]))
    rows=[];tasks=[];seen=set()
    for arm,d in data.items():
        result=d['pairwise']['results']
        for task in result.get('historical',[])+result.get('tasks',[]):
            if task.get('task'):
                tasks.append(dict(arm=arm,task=task['task'],**{k:task.get(k) for k in
                    ('seconds','opening_seconds','solve_seconds','control_seconds','extra_control_stats')}))
            for c in task.get('comparisons',[task]):
                agent=task.get('agent');opponent=c.get('opponent') or task.get('opponents') or task.get('opponent')
                if isinstance(opponent,list):opponent=opponent[0]
                estimates=c.get('estimates',{})
                method='combined_4096' if 'combined_4096' in estimates else 'combined_1024'
                e=estimates.get(method,c)
                if not e.get('seats') or (agent,opponent) in seen:continue
                seen.add((agent,opponent))
                e1024=estimates.get('combined_1024',{})
                half=e.get('balanced_half_width_pp',(e['balanced_ci95'][1]-e['balanced_ci95'][0])/2)
                oldhalf=e1024.get('balanced_half_width_pp',half)
                rows.append(dict(agent=agent,opponent=opponent,arm=arm,method=method,
                    balanced=e['balanced_win_percent'],ci=e['balanced_ci95'],halfwidth=half,
                    seats=e['seats'],variance_efficiency_4096_vs_1024=(oldhalf/half)**2,
                    halfwidth1024=oldhalf,historical=bool(task.get('historical')),
                    pooled=c.get('pooled_descriptive_1024')))
    training={arm:dict(status=d['status'],active=d.get('active'),queue=d['pairwise']['supervisor'],
        evaluations=[{k:e.get(k) for k in ('round','balanced_win_percent','balanced_ci95','seconds','training_seconds','seats')} for e in d.get('evaluations',[])],
        rounds=d.get('training',[])) for arm,d in data.items()}
    report=dict(captured_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),rows=rows,tasks=tasks,training=training)
    (out/'analysis.json').write_text(json.dumps(report,indent=2))
    table=['| Policy | Opponent | Samples/seat | P1 win % [95% CI] | P2 win % [95% CI] | Balanced win % [95% CI] |',
           '|---|---|---:|---:|---:|---:|']
    def interval(value,ci):return f'{value:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]'
    for r in rows:
        s=r['seats'];table.append(f"| {r['agent']} | {r['opponent']} | {s[0]['games']:,} | "+
            ' | '.join([interval(x['win_percent'],x['ci95']) for x in s]+[interval(r['balanced'],r['ci'])])+' |')
    (out/'scores.md').write_text('\n'.join(table)+'\n')
    print(json.dumps(dict(rows=[dict(agent=r['agent'],opponent=r['opponent'],balanced=r['balanced'],ci=r['ci'],
        p1=r['seats'][0]['win_percent'],p2=r['seats'][1]['win_percent'],n=r['seats'][0]['games'],
        efficiency=r['variance_efficiency_4096_vs_1024']) for r in rows],
        tasks=[{k:v for k,v in t.items() if k!='extra_control_stats'} for t in tasks],
        training={arm:dict(status=v['status'],queue=v['queue'],evaluations=[{k:x for k,x in e.items() if k!='seats'} for e in v['evaluations']],
            latest_round_fields=list(v['rounds'][-1]) if v['rounds'] else []) for arm,v in training.items()}),indent=2))
    if a.figure:plot(report,Path(a.figure))


def plot(report,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    labels=['H074','H152','L030','A011','B005'];pretty=['Hybrid74k','Hybrid152k','Legacy30','A11 broad','B5 selective']
    values=np.full((5,5),np.nan);half=np.zeros((5,5))
    for r in report['rows']:
        i,j=labels.index(r['agent']),labels.index(r['opponent'])
        values[i,j]=r['balanced'];values[j,i]=100-r['balanced'];half[i,j]=half[j,i]=r['halfwidth']
    fig,(ax,ax2)=plt.subplots(1,2,figsize=(15,6.9),gridspec_kw={'width_ratios':[1.05,1]},layout='constrained')
    fig.suptitle('5v5 frozen policy comparison | 13 November 2026',fontsize=19,fontweight='bold')
    ax.imshow(values,cmap='RdBu',vmin=48.5,vmax=51.5)
    ax.set_xticks(range(5),pretty,rotation=35,ha='right');ax.set_yticks(range(5),pretty)
    ax.set_title('Row policy wins, averaged across both seats\nEach cell: estimate ± 95% CI half-width',fontsize=12)
    for i in range(5):
        for j in range(5):
            text='—' if i==j else f'{values[i,j]:.2f}%\n±{half[i,j]:.2f} pp'
            ax.text(j,i,text,ha='center',va='center',fontsize=11,color='black')
    ordered=sorted(report['rows'],key=lambda r:(labels.index(r['agent']),labels.index(r['opponent'])))
    y=np.arange(len(ordered))[::-1]
    for yy,r in zip(y,ordered):
        lo,hi=r['ci'];color='#176f4d' if lo>50 else '#b3473b' if hi<50 else '#5c6470'
        ax2.errorbar(r['balanced']-50,yy,xerr=r['halfwidth'],fmt='o',color=color,capsize=4)
    ax2.axvline(0,color='#555555',lw=1)
    ax2.set_yticks(y,[f"{r['agent']} vs {r['opponent']}" for r in ordered])
    ax2.set_xlabel('Balanced win-rate margin above 50% (percentage points)')
    ax2.set_title('All ten matchups with 95% sampling intervals',fontsize=12)
    ax2.minorticks_on();ax2.tick_params(axis='y',which='minor',left=False)
    ax2.grid(axis='x',which='major',alpha=.3);ax2.grid(axis='x',which='minor',alpha=.12)
    for ax0 in (ax,ax2):
        for spine in ax0.spines.values():spine.set_visible(False)
    fig.supxlabel('Head-to-head results, not exploitability. Search agents were not trained as exploiters of these opponents.\nNew data only, except the retained Legacy30 / Hybrid74k pool. Individual 95% CIs; no multiple-comparison adjustment.',fontsize=10)
    path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=180);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs_pairwise_overnight_20261113')
    p.add_argument('--cached',action='store_true');p.add_argument('--figure');main(p.parse_args())
