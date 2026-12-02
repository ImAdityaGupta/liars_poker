"""Freeze evidence and render the 29-November six-rank 5v5 retrospective."""
from pathlib import Path
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'docs/data'
FIG=ROOT/'docs/figures'
SNAP=DATA/'showdown55_retrospective_20261129.json'

def read(name): return json.loads((DATA/name).read_text(encoding='utf-8-sig'))

def freeze():
    names=['pbs_all_frozen_matrix_20261126.json','pbs_opening_review_20261128.json',
           'pbs_opening_actions_G50_20261129.json','pbs_opening_actions_2x2_50_20261129.json']
    matrix,opening,g50,game=map(read,names)
    def score(left,right):
        row=next(x for x in matrix['pairs'] if {x['left'],x['right']}=={left,right})
        win,ci=row['win'],row['ci']
        if row['left']!=left:win,ci=100-win,[100-ci[1],100-ci[0]]
        return dict(policy=left,opponent=right,win=win,ci=ci,n=row['n'])
    result=dict(utc=matrix['utc'],sources={n:hashlib.sha256((DATA/n).read_bytes()).hexdigest() for n in names},
                benchmark=[score(p,'H152') for p in ['H074','L030','A011','HALF0','N006','C4','G50','G0','2x2_50']],
                latest=[score('2x2_50',p) for p in ['H152','A011','G50','G0']],
                openings={p:{k:v for k,v in z.items() if k in ('claim_percent','high_card_percent','pair_percent','groups')}
                          for p,z in opening['policies'].items()},diagnostics={})
    for z in [g50,game]:
        lo,hi,proxy,w=(np.array(z[k]) for k in ['lower','upper','call_proxy','weights'])
        best=lo.argmax(0)
        others=hi.copy();others[best,np.arange(len(w))]=-1
        cert=lo.max(0)>others.max(0)
        pair=lo[6:].max(0)>hi[:6].max(0)
        high=lo[:6].max(0)>hi[6:].max(0)
        result['diagnostics'][z['policy']]=dict(summary=z['summary'],seconds=z['seconds'],
            nodes=z['nodes'],frontiers=z['frontiers'],mass_error=z['mass_error'],
            certified_unique_best_deal_percent=float(100*w@cert),
            certified_pair_over_all_high_deal_percent=float(100*w@pair),
            certified_high_over_all_pair_deal_percent=float(100*w@high))
    SNAP.write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result

def style(ax,xminor=None,yminor=None):
    for s in ['top','right']:ax.spines[s].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='x',which='major',alpha=.27)
    if xminor:
        ax.xaxis.set_minor_locator(MultipleLocator(xminor));ax.grid(axis='x',which='minor',alpha=.10)
    if yminor:
        ax.yaxis.set_minor_locator(MultipleLocator(yminor));ax.grid(axis='y',which='major',alpha=.25)

def save(fig,name):
    fig.savefig(FIG/f'{name}.png',dpi=180,bbox_inches='tight',facecolor='white')
    fig.savefig(FIG/f'{name}.svg',bbox_inches='tight',facecolor='white')
    plt.close(fig)

def strength(d):
    fig,axs=plt.subplots(1,2,figsize=(13,6.5),gridspec_kw={'width_ratios':[1.25,1]})
    fig.subplots_adjust(wspace=.44,top=.81,bottom=.18,left=.13,right=.96)
    fig.suptitle('Search policies beat the hybrid reference; richer leaves have not separated from G50',
                 x=.04,ha='left',fontsize=16,weight='bold',y=.98)
    fig.text(.04,.91,'Balanced win rate = average of the policy’s win rates in the two seats. Bars: reported 95% sampling intervals.',fontsize=11)
    labels=['H074 · hybrid','L030 · neural search','A011 · stronger targets','HALF0 · analytic leaves',
            'N006 · learned correction','C4 · larger opening','G50 · regularized handoff','G0 · unguarded handoff','2x2_50 · richer leaf game']
    for ax,rows,title in zip(axs,[d['benchmark'],d['latest']],['Against H152, the 152k-update hybrid','2x2_50 against selected references']):
        ax.set_title(title,loc='left',fontsize=12,pad=18,weight='bold')
        for i,r in enumerate(rows):
            color='#246c98' if ax is axs[0] else '#087d75'
            ax.errorbar(r['win'],i,xerr=[[r['win']-r['ci'][0]],[r['ci'][1]-r['win']]],
                        fmt='o',color=color,capsize=3,ms=6,lw=1.8)
            ax.text(.98,i+(.36 if ax is axs[0] else .20),f"{r['win']:.3f}%",transform=ax.get_yaxis_transform(),ha='right',fontsize=9,color='#444444')
        ax.axvline(50,color='#444444',ls='--',lw=1)
        ax.set_yticks(range(len(rows)),labels if ax is axs[0] else [r['opponent'] for r in rows])
        ax.set_ylim(len(rows)-.15,-.55)
        ax.set_xlim(49.35 if ax is axs[0] else 49.85,52.25 if ax is axs[0] else 51.65)
        ax.xaxis.set_major_locator(MultipleLocator(.5));style(ax,.1)
        ax.set_xlabel('Balanced win rate (%)')
    fig.text(.04,.08,'Different training budgets and sample counts: this is a common-opponent comparison, not a learning curve or an exploitability ranking.',fontsize=10)
    fig.text(.04,.045,f"Evidence frozen {d['utc']}. Latest G50/G0 comparisons: {d['latest'][2]['n']:,} trajectories per seat; controls integrate additional chance outcomes.",fontsize=10,color='#555555')
    save(fig,'showdown55_strength_20261129')

def openings(d):
    fig,axs=plt.subplots(1,2,figsize=(13,5.6),gridspec_kw={'width_ratios':[1,1.15]})
    fig.subplots_adjust(wspace=.40,top=.79,bottom=.24,left=.15,right=.97)
    fig.suptitle('The large move toward pairs happened before the 2×2 leaf game',x=.04,ha='left',fontsize=17,weight='bold',y=.97)
    g=d['openings']['G0_G50'];s=d['openings']['2x2_50']
    sets=[(67.410,32.443),(g['high_card_percent'],g['pair_percent']),(s['high_card_percent'],s['pair_percent'])]
    colors=['#3685b8','#c56a30','#aaaaaa']
    for i,(high,pair) in enumerate(sets):
        axs[0].barh(i,high,color=colors[0],height=.6)
        axs[0].barh(i,pair,left=high,color=colors[1],height=.6)
        axs[0].barh(i,100-high-pair,left=high+pair,color=colors[2],height=.6)
        axs[0].text(high/2,i,f'{high:.1f}%',ha='center',va='center',color='white',weight='bold')
        axs[0].text(high+pair/2,i,f'{pair:.1f}%',ha='center',va='center',color='white',weight='bold')
    axs[0].set_yticks(range(3),['Original M\nlarge opening · 8192','Refitted M\nG0 / G50 / G100 · 4096','2×2 leaves\n2x2_50 · 8192'])
    axs[0].set_ylim(2.6,-.6);axs[0].set_xlim(0,100);axs[0].set_xlabel('Opening frequency (%)');style(axs[0],10)
    from matplotlib.patches import Patch
    axs[0].legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,['High card','Pair','Other'])],loc='upper left',bbox_to_anchor=(0,1.20),ncol=3,frameon=False,fontsize=10)
    inds=np.array([5,6,7,8,9,10,11]);x=np.arange(len(inds));width=.37
    for off,z,label,c in [(-width/2,g,'G50','#666f78'),(width/2,s,'2x2_50','#087d75')]:
        y=np.array(z['claim_percent'])[inds]
        axs[1].bar(x+off,y,width=width,color=c,label=label)
    axs[1].set_xticks(x,['6 high','11','22','33','44','55','66'])
    axs[1].set_ylabel('Opening frequency (%)');axs[1].set_ylim(0,37)
    axs[1].yaxis.set_major_locator(MultipleLocator(5));axs[1].grid(axis='y',alpha=.25);axs[1].set_axisbelow(True)
    axs[1].spines[['top','right']].set_visible(False);axs[1].legend(frameon=False,ncol=2,loc='upper left')
    fig.text(.04,.115,'Exact physical-deal weighting of saved policy rows; no sampling intervals. “66” means a pair of sixes across both hands.',fontsize=10)
    fig.text(.04,.07,'The refitted and 2×2 policies both open pairs on about 70% of hands with no private pair. This is a mixed strategy, not “bid your own pair”.',fontsize=10)
    fig.text(.04,.025,'These opening marginals do not determine playing strength. M, solve length and tree differ across the three historical policies.',fontsize=10,color='#555555')
    save(fig,'showdown55_openings_20261129')

def action_bounds(d):
    fig,axs=plt.subplots(1,2,figsize=(13,6),sharey=True)
    fig.subplots_adjust(wspace=.13,top=.78,bottom=.18,left=.07,right=.98)
    fig.suptitle('An opening-only action diagnostic leaves substantial strategic value unresolved',x=.04,ha='left',fontsize=16,weight='bold',y=.98)
    fig.text(.04,.91,'Force each opening for the same physical distribution of hands; use G50 as the common P2 opponent.',fontsize=11)
    fig.text(.04,.865,'Vertical bars are worst-case tail bounds, NOT confidence intervals. Dots use immediate CALL at the frontier (a surrogate).',fontsize=10,color='#8a4d1c')
    for ax,(name,z) in zip(axs,d['diagnostics'].items()):
        rows=z['summary'];lo=np.array([r['lower_percent'] for r in rows]);hi=np.array([r['upper_percent'] for r in rows]);proxy=np.array([r['call_proxy_percent'] for r in rows]);x=np.arange(12)
        ax.vlines(x,lo,hi,color='#9eb9ca',lw=6,alpha=.8,label='Any suffix payoff in [0, 1]')
        ax.scatter(x,proxy,c='#aa531e',s=25,zorder=3,label='CALL-at-frontier proxy')
        ax.axhline(50,c='#555555',ls='--',lw=1)
        ax.set_title(f'{name}: forced opening + its saved P1 continuation',fontsize=11,loc='left')
        ax.set_xticks(x,['H1','H2','H3','H4','H5','H6','11','22','33','44','55','66'],fontsize=9)
        ax.set_xlabel('Forced first claim (H6 = 6 high)');ax.set_ylim(10,90)
        ax.yaxis.set_major_locator(MultipleLocator(10));ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
    axs[0].set_ylabel('P1 win probability (%)')
    axs[1].legend(loc='upper right',frameon=False,fontsize=9)
    fig.text(.04,.07,'All 246 private hands and compatible deals are integrated exactly. The computation stops when either frozen opening first lacks a row.',fontsize=10)
    fig.text(.04,.03,'This rules out claiming full-game action indifference from the saved opening alone. It does not establish which opening is optimal.',fontsize=10,color='#555555')
    save(fig,'showdown55_action_bounds_20261129')

def convergence(d):
    z=d['convergence'];fig,axs=plt.subplots(1,2,figsize=(12,5.7),gridspec_kw={'width_ratios':[.8,1.5]})
    fig.subplots_adjust(wspace=.40,left=.09,right=.98,top=.79,bottom=.20)
    fig.suptitle('More CFR updates solved the opening better; whole-game improvement remained unresolved',
                 x=.035,y=.98,ha='left',fontsize=15,weight='bold')
    fig.text(.035,.91,'Same 3.12M-edge original-M opening; two published averages. Different y-axes measure different objects.',fontsize=11)
    ax=axs[0];ax.plot([0,1],z['local_pp'],'o-',color='#246c98',lw=2)
    ax.set_xticks([0,1],['4,096','8,192']);ax.set_xlabel('Opening CFR+ updates')
    ax.set_xlim(-.35,1.35);ax.set_ylim(.01,.065)
    ax.set_ylabel('Local CALL/M-game gap (percentage points)')
    ax.yaxis.set_major_locator(MultipleLocator(.01));ax.grid(axis='y',alpha=.25);ax.spines[['top','right']].set_visible(False)
    for i,v in enumerate(z['local_pp']):ax.annotate(f'{v:.4f} pp',(i,v),xytext=(0,10),textcoords='offset points',ha='center')
    ax.set_title('Tree and leaf model only',fontsize=12,loc='left',pad=18,weight='bold')
    ax=axs[1];x=np.arange(3)
    for offset,key,c,label in [(-.11,'4096','#246c98','4,096 updates · 256/seat'),(.11,'8192','#c56a30','8,192 updates · 320/seat')]:
        r=np.array(z['whole_game'][key]);ax.errorbar(x+offset,r[:,0],yerr=np.stack((r[:,0]-r[:,1],r[:,2]-r[:,0])),
            fmt='o',capsize=4,ms=6,color=c,lw=2,label=label)
    ax.axhline(0,color='#555555',ls='--',lw=1)
    ax.set_xticks(x,['Own D1','Minraise once\nthen D1','Minraise twice\nthen D1'])
    ax.set_ylabel('Whole-game attacker gap (percentage points)');ax.set_ylim(-2.7,4.3)
    ax.yaxis.set_major_locator(MultipleLocator(1));ax.yaxis.set_minor_locator(MultipleLocator(.5))
    ax.grid(axis='y',which='major',alpha=.25);ax.grid(axis='y',which='minor',alpha=.10)
    ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False,loc='upper left',fontsize=10)
    ax.set_title('Actual play against restricted attackers',fontsize=12,loc='left',pad=18,weight='bold')
    fig.text(.035,.07,'Right: gap = 100% − P1 win% − P2 win%; bars are 95% sampling intervals. Paired tests found no resolved combined-gap improvement.',fontsize=10)
    fig.text(.035,.03,'A zero or negative restricted-attacker gap is not a certificate of equilibrium. Evidence: 25 November large-opening review.',fontsize=10,color='#555555')
    save(fig,'showdown55_convergence_20261129')

if __name__=='__main__':
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'svg.fonttype':'none'})
    d=json.loads(SNAP.read_text()) if SNAP.exists() else freeze()
    if 'convergence' not in d:
        source='docs/experiments/showdown_rank6/2026-11-25_07-30-00_large_opening_overnight.md'
        d['convergence']=dict(source=source,source_sha256=hashlib.sha256((ROOT/source).read_bytes()).hexdigest(),
            local_pp=[.049508,.017162],whole_game={'4096':[[.416,-.127,.960],[1.907,.504,3.310],[-.886,-2.324,.553]],
                                                  '8192':[[.023,-.490,.536],[1.868,.679,3.058],[.636,-.721,1.993]]})
        SNAP.write_text(json.dumps(d,indent=2),encoding='utf-8')
    strength(d);openings(d);action_bounds(d);convergence(d)
    print(json.dumps({'snapshot':str(SNAP),'diagnostics':d['diagnostics']},indent=2))
