"""Download compact pilot metrics and plot actual fresh-D1 defender scores."""
from pathlib import Path
import json
import subprocess
ROOT=Path(__file__).resolve().parents[1]


def main():
    code='''
import json,pathlib
root=pathlib.Path('/root/liars_poker/artifacts/showdown_2v5_meta_20261031')
out={}
for name in ('belief_search_20261102','belief_search_zero_sum_20261102'):
 p=root/name;data={}
 for file in ('summary.json','precise_scores.json','opening_diagnostic.json','progress.json'):
  if (p/file).exists():data[file[:-5]]=json.loads((p/file).read_text())
 out[name]=data
print(json.dumps(out))
'''
    opts=['-i',str(Path.home()/'.ssh/arena_key'),'-o','BatchMode=yes','-o','ConnectTimeout=15']
    result=subprocess.run(['ssh',*opts,'-p','29368','root@ssh3.vast.ai','/venv/main/bin/python -'],input=code,text=True,capture_output=True,check=True,timeout=60)
    data=json.loads(result.stdout[result.stdout.find('{'):])
    path=ROOT/'docs/data/showdown_belief_search_20261102.json';path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data,indent=2),encoding='utf-8')
    first=data['belief_search_20261102'];second=data['belief_search_zero_sum_20261102']
    rows=[('Source hybrid',{s:first['precise_scores']['bootstrap'][s]['baseline'] for s in ('0','1')}),
          ('Initial search',{s:first['precise_scores']['bootstrap'][s]['search'] for s in ('0','1')}),
          ('5-minute search',first['summary']['fresh_d1'])]
    if second.get('summary'):rows.append(('Zero-sum corrected',second['summary']['fresh_d1']))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    fig,axes=plt.subplots(1,2,figsize=(10,4.8),sharey=True)
    colors=['#65758b','#d98d41','#cf5768','#297fa3']
    for seat,ax in enumerate(axes):
        for i,(name,scores) in enumerate(rows):
            z=scores[str(seat)];mean=z['win']*100
            ax.bar(i,mean,color=colors[i],width=.62)
            ax.errorbar(i,mean,yerr=[[100*(z['win']-z['low'])],[100*(z['high']-z['win'])]],color='#182536',capsize=4,fmt='none')
            ax.text(i,min(98,z['high']*100+3),f'{mean:.1f}%',ha='center',fontsize=10)
        ax.set_title(f'P{seat+1} vs its own fresh D1',loc='left',fontweight='bold')
        ax.set_xticks(range(len(rows)),[z[0].replace(' ','\n',1) for z in rows],fontsize=9)
        ax.set_ylim(0,100);ax.yaxis.set_major_locator(MultipleLocator(20));ax.yaxis.set_minor_locator(MultipleLocator(10))
        ax.grid(axis='y',which='major',alpha=.3);ax.grid(axis='y',which='minor',alpha=.12);ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Defender win rate (%)')
    fig.suptitle('Repeated local search: short 2v5 pilot',x=.08,ha='left',fontweight='bold',fontsize=14)
    fig.text(.08,.01,'64 games per seat; error bars: approximate 95% sampling intervals. Different seats have different game values.',fontsize=9,color='#495363')
    fig.tight_layout(rect=(0,.04,1,.94))
    dest=ROOT/'docs/figures/showdown_belief_search_20261102'
    fig.savefig(dest.with_suffix('.png'),dpi=160);fig.savefig(dest.with_suffix('.svg'));plt.close(fig)
    print(json.dumps({name:scores for name,scores in rows},indent=2))


if __name__=='__main__':main()
