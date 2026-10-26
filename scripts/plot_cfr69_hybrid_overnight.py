"""Plot exported hybrid audit data locally; no policy inference or simulation."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MultipleLocator

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/figures'
d=json.loads((OUT/'cfr69_hybrid_overnight_10500.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
    'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold'})
colors=['#5984ba','#179e92','#9273b2','#dc9b32','#c66b8c','#877660']
families=['High card','Pair','Two pair','Trips','Full house','Quads']
ev=d['evaluations'];base=ev[0]['metrics'];last=ev[-1]['metrics']
fig,axs=plt.subplots(2,2,figsize=(13,8.5),layout='constrained')
fig.set_facecolor('#f7f9fc')
for s in (1,2):
    ax=axs[0,s-1];k=f'P{s}_fresh_D1';x=[e['iteration'] for e in ev]
    y=np.array([e['metrics'][k]['win'] for e in ev])*100
    ci=np.array([e['metrics'][k]['ci95'] for e in ev])*100
    color=['#c26542','#188e89'][s-1]
    ax.fill_between(x,ci[:,0],ci[:,1],color=color,alpha=.15)
    ax.plot(x,y,'o-',color=color,ms=3,lw=2)
    ax.axhline(base[k]['win']*100,color='#586575',ls='--',lw=1,label='Starting policy')
    ax.set(title=f'P{s} vs its own fresh D1',xlabel='CFR+ updates',ylabel=f'P{s} win rate')
    ax.yaxis.set_major_formatter(PercentFormatter(100));ax.grid(alpha=.18)
    ax.legend(frameon=False)
    ax.set_xlim(2000,10700);ax.set_ylim(46,50)
    inset=ax.inset_axes([.52,.12,.43,.34])
    inset.plot(x,y,color=color,lw=1.2);inset.axhline(base[k]['win']*100,color='#586575',ls='--',lw=.7)
    inset.set(title='Full run',xticks=[0,10000],yticks=[20,40],ylim=(10,52))
    inset.tick_params(labelsize=7);inset.set_title('Full run',fontsize=8)
    ax=axs[1,s-1];names=['fresh_D1','B','J','prefix_B']
    y=np.array([last[f'P{s}_{n}']['delta_vs_baseline'] for n in names])*100
    ci=np.array([last[f'P{s}_{n}']['delta_ci95'] for n in names])*100
    ax.barh(range(4),y,color=[color if v>=0 else '#b77961' for v in y],height=.6)
    ax.errorbar(y,range(4),xerr=np.stack([y-ci[:,0],ci[:,1]-y]),fmt='none',ecolor='#30435a',capsize=4)
    ax.set(yticks=range(4),yticklabels=['Own fresh D1','Pure B','J',('R06+B' if s==1 else 'M10+B')],
        title=f'P{s}: change at update 10,500',xlabel='Win-rate change (percentage points)')
    ax.invert_yaxis();ax.axvline(0,color='#536577',lw=1);ax.grid(axis='x',alpha=.15)
fig.suptitle('Unrestricted hybrid: P2 improves; P1 has not recovered its starting strength',fontsize=16,weight='bold')
fig.supxlabel('65,536 deals per cell. Bands: marginal 95% CIs. Bars: paired 95% CIs vs start. D1 is a restricted attacker.',fontsize=10)
fig.savefig(OUT/'cfr69_hybrid_overnight_scores.png',dpi=175);plt.close(fig)

fig,axs=plt.subplots(2,2,figsize=(14,9),layout='constrained');fig.set_facecolor('#f7f9fc')
def stacked(ax,rows,names,labels,cols):
    rows=np.asarray(rows)*100;left=np.zeros(len(rows))
    for j,(lab,col) in enumerate(zip(labels,cols)):
        ax.barh(range(len(rows)),rows[:,j],left=left,color=col,label=lab,height=.62)
        for i,v in enumerate(rows[:,j]):
            if v>=5:ax.text(left[i]+v/2,i,f'{v:.1f}%',ha='center',va='center',color='white',weight='bold',fontsize=9)
        left+=rows[:,j]
    ax.set(yticks=range(len(rows)),yticklabels=names,xlim=(0,100));ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.legend(ncol=3,fontsize=8,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.13))
stacked(axs[0,0],[d['opening'][s]['family_mass'] for s in ['old','new']],
    ['Start: M10','Hybrid 10,500'],families,colors)
axs[0,0].set_title('P1 openings | exact chance-weighted probabilities')
p2=[]
for s in ['old','new']:
    p=np.array(d['opening'][s]['p2_first_on_old_opening'])
    p2.append([p[0]]+[p[np.array(g)+1].sum() for g in d['groups']])
for s in ['new_old','new_new']:
    p=np.array(d['games_by_match'][s]['action_mass_by_depth'][1])
    p2.append([p[0]]+[p[np.array(g)+1].sum() for g in d['groups']])
stacked(axs[0,1],p2,['R06 vs M10','New P2 vs M10','R06 vs new P1','New P2 vs new P1'],['Call']+families,['#465b70']+colors)
axs[0,1].axhline(1.5,color='#b2becb',lw=1,ls='--')
axs[0,1].set_title('P2 first reply | hold P1 fixed within each pair')
names=['old_old','new_old','old_new','new_new']
pretty=['Both starting','New P1 / starting P2','Starting P1 / new P2','Both new']
ax=axs[1,0];x=np.arange(5);width=.19
for j,(name,col) in enumerate(zip(names,['#8190a5','#d28d51','#249c90','#615cb0'])):
    row=d['games_by_match'][name]['stats'];v=np.array(row['mean'][4:])*100
    ci=np.array(row['ci95'])[:,4:]*100
    ax.bar(x+(j-1.5)*width,v,width,color=col,label=pretty[j],
        yerr=np.stack([v-ci[0],ci[1]-v]),capsize=2,error_kw={'elinewidth':.7})
ax.set(xticks=x,xticklabels=['1st','2nd','3rd','4th','5th+'],title='When games end',
    xlabel='Number of P1 decisions made when the game ends',ylabel='Share of games')
ax.yaxis.set_major_formatter(PercentFormatter(100));ax.legend(fontsize=8,frameon=False)
ax=axs[1,1]
for j,ix in enumerate([2,3]):
    vals=np.array([d['games_by_match'][n]['stats']['mean'][ix] for n in names])*100
    ci=np.array([d['games_by_match'][n]['stats']['ci95'] for n in names])[:,:,ix]*100
    ax.barh(np.arange(4)+(j-.5)*.32,vals,height=.32,color=['#d28d51','#249c90'][j],
        label=['P1 third decision','P2 third decision'][j],xerr=np.stack([vals-ci[:,0],ci[:,1]-vals]),capsize=2)
    for i,v in enumerate(vals):ax.text(v+.25,i+(j-.5)*.32,f'{v:.1f}%',va='center',fontsize=8)
ax.set(yticks=range(4),yticklabels=pretty,title='How often later play is reached');ax.invert_yaxis()
ax.set_xlim(0,max(ax.get_xlim()[1],max(vals)*1.2));ax.xaxis.set_major_formatter(PercentFormatter(100));ax.legend(fontsize=8,frameon=False)
fig.suptitle('How the policies changed their bidding',fontsize=18,weight='bold')
fig.supxlabel('Openings and replies to M10 enumerated exactly; other panels use 65,536 paired deals. Bottom error bars: 95% CIs.',fontsize=10)
fig.savefig(OUT/'cfr69_hybrid_overnight_behavior.png',dpi=175);plt.close(fig)
print('Wrote score and behavior figures.')
