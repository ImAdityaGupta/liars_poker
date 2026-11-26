"""Exact opening marginals for the frozen five-policy 5v5 panel.

At the opening, own reach is constant, so the linear average of pre-update
current strategies is exactly the hidden-iterate mixture's first-action law.
No sampled games or finite population of hidden seeds is used here.
"""
import argparse,gc,json,os,sys,time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.run_pbs30 import atomic_json


@torch.no_grad()
def extract_search(search,updates,log=lambda **kw:None):
    root=search.d.new_full((1,len(search.d)),1/len(search.d))
    checkpoints={}
    if hasattr(search,'stream_opening'):
        engine=search._engine(-1,0,1)
        tree=engine.tree;edges=tree.levels[0]['edges'];columns=tree.column[edges]
        def observe(it,p,b):
            if it in (128,512,1024,2048,4096) or it==updates:
                checkpoints[it]=b[0,edges].T.cpu().numpy().copy()
        engine.run(root,root,updates,values=False,observer=observe,log=log)
        policy=checkpoints[updates]
    else:
        solved=search.solve(-1,0,root,root,updates,draws=torch.tensor([updates],device=root.device),values=False)
        tree=search.tree(-1,0);edges=tree.levels[0]['edges'];columns=tree.column[edges]
        policy=solved['belief_policy'][0,edges].T.cpu().numpy()
        checkpoints[updates]=policy.copy()
    assert np.isfinite(policy).all() and (policy>=0).all()
    np.testing.assert_allclose(policy.sum(1),1,atol=3e-5)
    np.testing.assert_array_equal(columns.cpu().numpy(),np.arange(1,len(columns)+1))
    return policy,checkpoints


def extract(a):
    from scripts.run_pbs_pairwise_matrix import ROOT,references,build_search,sha
    from scripts.pbs55_runtime import game55,Opponent55,SPEC
    from liars_poker.core import possible_starting_hands
    from liars_poker.env import rules_for_spec
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.manual_seed(261113);torch.set_float32_matmul_precision('high')
    torch.use_deterministic_algorithms(True)
    d,t,c=game55(a.device);refs=references();rules=rules_for_spec(SPEC)
    hands=possible_starting_hands(SPEC)
    meta=dict(hands=[list(h) for h in hands],claims=[dict(kind=kind,requirements=list(rules.claim_requirements(i)))
        for i,(kind,value) in enumerate(rules.claims)],hand_weights=d.double().sum(1).cpu().tolist(),
        exact_deal_weighting=True,search_mixture='sum(t * pre-update current root policy) / sum(t)',
        updates=a.updates,spec='rank6, four suits, 5v5, 69 claims')
    np.savez_compressed(out/'deal.npz',d=d.cpu().numpy(),truth=t.cpu().numpy(),counts=c.cpu().numpy())
    atomic_json(out/'metadata.json',meta)
    panel=json.loads((ROOT/'canonical_panel.json').read_text())
    def log(**kw):
        row=dict(policy=current,**kw,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'status.json',row)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    for current in a.policies:
        path=out/f'{current}.npz'
        if path.exists():continue
        started=time.perf_counter();log(kind='opening_start')
        if current.startswith('H'):
            op=Opponent55(refs[current],device=a.device)
            policy=op.tensor_probabilities([0],0)[0,:,1:].cpu().numpy();checkpoints={};del op
            identity=panel['policies'][current]
        else:
            search=build_search(current,d,t,c,refs,device=a.device)
            policy,checkpoints=extract_search(search,a.updates,log)
            identity=panel['policies'][current];search.clear();del search
        np.testing.assert_allclose(policy.sum(1),1,atol=3e-5)
        np.savez_compressed(path,policy=policy,**{f'update_{i}':p for i,p in checkpoints.items()})
        seconds=time.perf_counter()-started
        atomic_json(out/f'{current}_manifest.json',dict(policy=current,seconds=seconds,updates=0 if current.startswith('H') else a.updates,
            identity=identity,shape=list(policy.shape),sha256=sha(path)))
        gc.collect()
        if a.device=='cuda':torch.cuda.empty_cache()
        log(kind='opening_complete',seconds=seconds)
        # Publish each completed policy, so the cheap rows remain useful while
        # later four-ply openings are still being reconstructed.
        report(a)
    log(kind='all_openings_complete')


def claim_label(claim):
    req=claim['requirements']
    if claim['kind']=='RankHigh':return f'{req[0][0]} high'
    return ''.join(str(rank)*n for rank,n in req)


def report(a):
    out=Path(a.out);meta=json.loads((out/'metadata.json').read_text());pack=np.load(out/'deal.npz')
    d=pack['d'].astype(float);d/=d.sum();truth=pack['truth'];counts=pack['counts'];weights=d.sum(1)
    kinds=['RankHigh','Pair','TwoPair','Trips','FullHouse','Quads'];names=['High card','Pair','Two pair','Trips','Full house','Quads']
    claims=meta['claims'];labels=[claim_label(c) for c in claims];hands=[''.join(map(str,h)) for h in meta['hands']]
    blocks=np.array([kinds.index(c['kind']) for c in claims]);policies={p:np.load(out/f'{p}.npz')['policy'].astype(float) for p in a.policies if (out/f'{p}.npz').exists()}
    conditional_truth=(d[:,:,None]*truth).sum(1)/weights[:,None]
    supported=np.array([[all(row[rank-1]>=n for rank,n in cl['requirements']) for cl in claims] for row in counts])
    metrics={};examples={};tv={}
    def entropy(p):return -(p*np.log2(np.maximum(p,1e-300))).sum(-1)
    for tag,p in policies.items():
        marginal=weights@p;category=np.array([p[:,blocks==i].sum(1) for i in range(6)]).T
        row=dict(categories=(weights@category*100).tolist(),claim_percent=(marginal*100).tolist(),
            mean_claim=float(marginal@np.arange(1,70)),conditional_entropy_bits=float(weights@entropy(p)),
            hand_information_bits=float(entropy(marginal)-weights@entropy(p)),
            claim_true_percent=float((weights[:,None]*p*conditional_truth).sum()*100),
            own_hand_sufficient_percent=float((weights[:,None]*p*supported).sum()*100),
            top_claims=[dict(claim=labels[i],percent=float(marginal[i]*100)) for i in np.argsort(-marginal)[:8]])
        metrics[tag]=row
        examples[tag]={hand:dict(categories=(category[i]*100).tolist(),
            top_actions=[dict(claim=labels[j],percent=float(p[i,j]*100)) for j in np.argsort(-p[i])[:5]]) for i,hand in enumerate(hands)}
    for left,p in policies.items():
        tv[left]={}
        for right,q in policies.items():
            perhand=np.abs(p-q).sum(1)/2
            tv[left][right]=dict(weighted_percent=float(weights@perhand*100),
                top_hands=[dict(hand=hands[i],tv_percent=float(perhand[i]*100),deal_percent=float(weights[i]*100)) for i in np.argsort(-perhand)[:10]],
                top_contributors=[dict(hand=hands[i],tv_percent=float(perhand[i]*100),deal_percent=float(weights[i]*100)) for i in np.argsort(-weights*perhand)[:10]])
    result=dict(metadata=meta,metrics=metrics,examples=examples,tv=tv,category_names=names)
    atomic_json(out/'analysis.json',result)
    print(json.dumps(dict(metrics=metrics,tv={p:{q:v['weighted_percent'] for q,v in row.items()} for p,row in tv.items()}),indent=2))
    if a.figure:
        plot(result,policies,blocks,labels,weights,Path(a.figure))
        plot_hands(result,tags=list(policies),path=Path(a.figure).with_stem(Path(a.figure).stem+'_hands'))
    if a.md:write_report(result,policies,Path(a.md),a.figure)


def plot(result,policies,blocks,labels,weights,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    colors=['#8c9db0','#247ba0','#70b785','#f3bc50','#c6759a','#7859a6'];tags=list(policies)
    fig,(top,bottom)=plt.subplots(2,1,figsize=(15,10),gridspec_kw={'height_ratios':[1,1.7]},layout='constrained')
    fig.suptitle('5v5 opening moves: hybrids versus frozen search policies',fontsize=19,fontweight='bold')
    left=np.zeros(len(tags))
    for i,(name,color) in enumerate(zip(result['category_names'],colors)):
        values=np.array([result['metrics'][tag]['categories'][i] for tag in tags])
        top.barh(tags,values,left=left,color=color,label=name)
        for j,v in enumerate(values):
            if v>=3:top.text(left[j]+v/2,j,f'{v:.1f}%',ha='center',va='center',fontsize=11)
        left+=values
    top.invert_yaxis();top.set_xlim(0,100);top.set_xlabel('Opening probability (%) — exact deal weighting')
    top.xaxis.set_major_locator(MultipleLocator(10));top.xaxis.set_minor_locator(MultipleLocator(5));top.grid(axis='x',alpha=.2)
    top.legend(ncol=6,loc='upper center',bbox_to_anchor=(.5,1.3),frameon=False)
    x=np.arange(69);width=.8/len(tags)
    for j,tag in enumerate(tags):bottom.bar(x+(j-(len(tags)-1)/2)*width,weights@policies[tag]*100,width,label=tag)
    for i in range(6):
        ids=np.where(blocks==i)[0];bottom.axvline(ids[0]-.5,color='#777',lw=.8)
        bottom.axvspan(ids[0]-.5,ids[-1]+.5,color=colors[i],alpha=.07)
        bottom.text((ids[0]+ids[-1])/2,1.025,result['category_names'][i],transform=bottom.get_xaxis_transform(),ha='center',fontsize=10)
    bottom.set_xticks(x,labels,rotation=90,fontsize=7);bottom.set_xlim(-.6,68.6);bottom.set_ylabel('Opening probability (%)')
    bottom.yaxis.set_minor_locator(MultipleLocator(1));bottom.grid(axis='y',which='major',alpha=.25);bottom.grid(axis='y',which='minor',alpha=.08)
    bottom.legend(frameon=False);bottom.set_xlabel('Claim, in legal order; repeated digits denote repeated ranks')
    for ax in (top,bottom):
        ax.set_axisbelow(True)
        for s in ('top','right'):ax.spines[s].set_visible(False)
    fig.supxlabel('Search: exact linear mixture of all 4,096 opening iterates. Hybrids: published averaged policy.\nSix ranks, four suits, five cards each. Different game from the historical 4v4 opening analysis.',fontsize=10)
    path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=180);plt.close(fig)


def plot_hands(result,tags,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import MultipleLocator
    colors=['#8c9db0','#247ba0','#70b785','#f3bc50','#c6759a','#7859a6']
    chosen=['12345','12366','11226','11126','44666','16666']
    fig,axes=plt.subplots(2,3,figsize=(15,9),layout='constrained')
    fig.suptitle('Same private hand, different opening choices',fontsize=19,fontweight='bold')
    for ax,hand in zip(axes.flat,chosen):
        left=np.zeros(len(tags))
        for category,color in enumerate(colors):
            v=np.array([result['examples'][tag][hand]['categories'][category] for tag in tags])
            ax.barh(tags,v,left=left,color=color)
            for i,value in enumerate(v):
                if value>=10:ax.text(left[i]+value/2,i,f'{value:.0f}',ha='center',va='center',fontsize=10)
            left+=v
        ax.set_title('Hand '+hand,fontweight='bold');ax.invert_yaxis();ax.set_xlim(0,100)
        ax.xaxis.set_major_locator(MultipleLocator(25));ax.xaxis.set_minor_locator(MultipleLocator(5))
        ax.set_xlabel('Opening probability (%)');ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
        for s in ('top','right'):ax.spines[s].set_visible(False)
    fig.legend(handles=[Patch(color=c,label=n) for c,n in zip(colors,result['category_names'])],
               ncol=6,loc='outside lower center',frameon=False)
    path.parent.mkdir(parents=True,exist_ok=True);fig.savefig(path,dpi=180);plt.close(fig)


def write_report(result,policies,path,figure):
    import os
    m=result['metrics'];names=result['category_names'];tags=list(policies)
    lines=['# 5v5: opening behaviour of hybrid and search policies','',
        '13 November 2026. This compares H074/H152 (hybrid74k/152k), L030 (legacy depth2 research round30), A011 (broad round11) and B005 (selective round5), matching the frozen pairwise evaluation panel.','',
        '## Method','',
        'Only P1\'s first action is analyzed. Enumerate all 246 rank-count hands and weight them by the exact 24-card, five-card deal distribution. Hands are not uniformly weighted. Search rows use the exact linear mixture of pre-update CFR strategies over all 4,096 iterations; at the root own reach is constant, so this equals the root row of the final matching average. This is not the final current iterate and uses no sampled games. All six claim types and all 69 claims are retained.','',
        'The small saved arrays are first-action marginals for analysis. They do not replace the correlated sampled whole-block policies used in matches. Uniform root likelihood factors enter search; the nonuniform deal probabilities are already represented by its chance matrix.','',
        'This is 5v5. The older M/mu opening analysis was 4v4, so similar behavioural changes do not establish that the same strategy is optimal in both games. Category changes describe behaviour, not their causal effect on strength.','']
    missing=[tag for tag in ('H074','H152','L030','A011','B005') if tag not in tags]
    if missing:lines[4:4]=['**Partial results:** waiting for '+', '.join(missing)+'. Only completed rows appear below.','']
    if figure:lines += [f'![Opening category shares and individual claims]({os.path.relpath(figure,path.parent).replace(chr(92),"/")})','']
    lines += ['## Reading the comparison','']
    if 'H074' in tags and 'H152' in tags:
        high0,high1=m['H074']['categories'][0],m['H152']['categories'][0]
        lines += [f'The hybrids change little: high-card openings go from **{high0:.2f}% to {high1:.2f}%**, with **{result["tv"]["H074"]["H152"]["weighted_percent"]:.2f}%** deal-weighted within-hand action variation. The historical 4v4 B-to-M10 comparison went from 48.4% to 0.5% high-card openings and from 50.8% to 92.2% pairs. The 5v5 hybrid trajectory does not show that shift.','']
    for tag in ('L030','A011','B005'):
        if tag not in tags or 'H152' not in tags:continue
        v=m[tag]['categories'];base=m['H152']['categories']
        lines += [f'**{tag} versus hybrid152k:** high card {v[0]:.2f}% ({v[0]-base[0]:+.2f} pp); pairs {v[1]:.2f}% ({v[1]-base[1]:+.2f} pp); two pair {v[2]:.2f}%; trips {v[3]:.2f}%. Within-hand action variation is {result["tv"][tag]["H152"]["weighted_percent"]:.2f}%.','']
    lines += ['A011 and B005 both use a full four-ply opening here; B\'s selective tree applies to later blocks. Their opening differences therefore reflect different learned continuation values, rather than different opening action coverage. L030 uses a two-ply opening. All use 4,096 updates. This analysis isolates behaviour; it does not show that any particular opening change caused the pairwise score differences.','']
    lines += ['## Opening categories','', '| Policy | '+' | '.join(names)+' |','|---|'+'---:|'*6]
    for tag in tags:lines.append('| '+tag+' | '+' | '.join(f'{v:.3f}%' for v in m[tag]['categories'])+' |')
    lines += ['','## Additional descriptive measures','','| Policy | Mean claim number | Entropy given hand, bits | Hand/action information, bits | Claim true | Own hand alone proves claim |','|---|---:|---:|---:|---:|---:|']
    for tag in tags:
        r=m[tag];lines.append(f"| {tag} | {r['mean_claim']:.2f} | {r['conditional_entropy_bits']:.3f} | {r['hand_information_bits']:.3f} | {r['claim_true_percent']:.2f}% | {r['own_hand_sufficient_percent']:.2f}% |")
    lines += ['','Claim truth integrates over the opponent\'s compatible random hand before any action. It is not a continuation win rate. Own-hand support means all claimed ranks/counts are already present in P1\'s five cards. The mean claim index is descriptive, not a linear measure of strategic aggression.','',
        '## Concrete hands','','Repeated digits denote rank multiplicity: `12366` means one each of ranks 1, 2, 3 and two sixes. Listed probabilities are conditioned on exactly that rank-count hand.','']
    if figure:
        hands_figure=Path(figure).with_stem(Path(figure).stem+'_hands')
        lines += [f'![Opening choices for six fixed private hands]({os.path.relpath(hands_figure,path.parent).replace(chr(92),"/")})','']
    chosen=['12345','23456','11234','12366','11226','11126','44666','16666']
    if 'A011' in tags and 'H152' in tags:
        for h in result['tv']['A011']['H152']['top_contributors'][:3]:
            if h['hand'] not in chosen:chosen.append(h['hand'])
    for hand in chosen:
        lines += [f'### Hand {hand}','','| Policy | High card | Pair | Two pair | Trips | Full house / quads | Most likely openings |','|---|---:|---:|---:|---:|---:|---|']
        for tag in tags:
            r=result['examples'][tag][hand];v=r['categories'];actions=', '.join(f"{x['claim']} ({x['percent']:.1f}%)" for x in r['top_actions'][:3])
            lines.append('| '+tag+' | '+' | '.join(f'{x:.1f}%' for x in [*v[:4],sum(v[4:])])+' | '+actions+' |')
        lines+=['']
    lines += ['## Within-hand policy differences','','Deal-weighted total variation measures how much first-action probability moves for the same hand. It is distinct from changes in category totals.','', '| Policy | '+' | '.join(tags)+' |','|---|'+'---:|'*len(tags)]
    for tag in tags:lines.append('| '+tag+' | '+' | '.join(f"{result['tv'][tag][other]['weighted_percent']:.2f}%" for other in tags)+' |')
    lines += ['','## Reproduction','','Driver: `scripts/analyze_pbs_opening_policies.py`. Retained evidence: `artifacts/pbs_opening_comparison_20261113/`, with compact per-policy hand/action tables, metadata, exact deal weights, manifests, and machine-readable analysis. Search table extraction does not alter any policy or training recipe.','']
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs_opening_comparison_20261113')
    p.add_argument('--policies',nargs='+',default=['H074','H152','L030','A011','B005'])
    p.add_argument('--updates',type=int,default=4096);p.add_argument('--device',default='cuda')
    p.add_argument('--report-only',action='store_true');p.add_argument('--figure');p.add_argument('--md');a=p.parse_args()
    if not a.report_only:extract(a)
    report(a)
