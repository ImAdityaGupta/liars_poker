"""Build an offline interactive architecture visual and a shareable figure."""
import html
import json
import textwrap
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'docs/figures'

LANES=[
 dict(id='rebel',title='A · ReBeL',subtitle='Search + learning + block play',color='#247a76',
      boxes=[
       ('Public belief state','Public state + beliefs over hands',
        'A public state alone does not specify a continuation value. The beliefs are part of the search state. In our card game their exact representation includes the correlated deal kernel.'),
       ('Bounded tabular search','An action distribution for each hand',
        'The local search jointly adjusts both players’ strategies. Hidden hands remain hidden: each action row is indexed by the acting player’s hand. CALL branches can end immediately.'),
       ('Values at current leaf beliefs','Terminal: exact · otherwise: network',
        'Changing a candidate action distribution changes the beliefs at descendant leaves. The value provider must respond to that change. A lookup keyed only by public history would fail this requirement.'),
       ('Back up → update → repeat','Repeat inside this local tree',
        'The reference implementation computes reaches, queries leaf values, backs up values and updates regrets. The selected search configuration determines the weighting of accumulated values and strategies.')],
      learn=('TRAIN','Search root targets → replay → fit',
             'The released training runner samples an intermediate iterate, explores toward a leaf, finishes the local solve and stores root values. A later search begins at the sampled state. This creates training data at states influenced by search.'),
      play=('PLAY','Private iterate → block → new solve',
            'The released sampled-to-leaf evaluator retains the selected local strategy inside the block and propagates its associated beliefs. It starts a new solve at a nonterminal boundary. Training exploration is not added during evaluation.')),
 dict(id='learned',title='B · Our learned path',subtitle='Pieces implemented; loop not yet reliable',color='#466eb0',
      boxes=[
       ('Bluff Poker belief state','Last claim + actor + x, y + deal D',
        'We store own-action likelihood factors x and y. The joint posterior is proportional to D[h1,h2] × x[h1] × y[h2]. Card removal is retained; the two hands are not treated as independent.'),
       ('GPU tabular CFR+','Local depths 2, 4 and 6 tested',
        'Our alternating solver clips negative cumulative regrets and uses linear, own-reach strategy averaging. This is not literally Linear CFR. The difference merits a controlled check, but has not been shown to cause the shallow-search failures.'),
       ('Rich PBS value network','Two hand-value vectors; exact CALL',
        'The current rich model includes full range factors, square-root/log transforms, conditional truth features for all claims and actor symmetry. At each query it returns a value for every hand of both players, not one scalar win probability.'),
       ('Back up → update → repeat','Beliefs recomputed each iterate',
        'The network’s conditional value is multiplied by opponent/deal counterfactual mass before backing up. Zero-own-reach hands still matter. This core accounting has focused small-game tests.')],
      learn=('TRAIN','Teacher fits + bounded bootstrap trials',
             'We trained supervised small-game teachers and targeted refinements. We also tried four bounded bootstrap rounds; they did not improve the selected incumbent. A sustained, consistently improving learned search loop remains unproven.'),
      play=('PLAY','Sampled or averaged blocks: two tests',
            'Sampled blocks select an iterate and retain its local policy; averaged blocks retain the local reach-weighted average. Both resolve at boundaries. These are separate deployment choices, not two names for the same policy. Our sampled variant also has a terminal-average exception and 0.01% action smoothing.')),
 dict(id='oracle',title='C · Our oracle diagnostic',subtitle='Tests the value interface; expensive tails',color='#ad6e2b',
      boxes=[
       ('Same Bluff Poker belief state','Ordinary 18 claims · 10 hands / seat',
        'The experiment uses the ordinary 18-claim game, not the six-rank Showdown 2v2 game. The network is monitored on queried beliefs but is not used to supply search values.'),
       ('Depth-two opening CFR+','P1 claim c → P2 call or raise r',
        'Two public actions means one decision by each player. After a raise, P1 is to act at a leaf. All legal opening claims and responses are represented; no action abstraction is used.'),
       ('Solve every tail to terminal','Adaptive teacher gap ≤ 0.02 points',
        'Each oracle query solves 136 nonterminal continuations, grouped into 16 batches. Their trees collectively contain about 262,000 public nodes. Local gap tolerance does not certify uniform error for every hand. Terminal policies are retained with their values.'),
       ('Back up → update → repeat','About two oracle calls per update',
        'Values change with the current ranges. Exact duplicate queries are cached. Terminal teachers use fused kernels and cached CUDA graphs. Nevertheless, supplying values consumed 99.58% of this run.')],
      learn=('LEARNING','No new network fitted in this run',
             'We saved oracle queries and values for subsequent analysis. Evaluating the existing network on those queries is not a neural replacement experiment, and is not evidence of successful bootstrapped learning.'),
      play=('EVALUATION','Matched tails + complete-policy mixture',
            'Every opening iterate is joined to the terminal policies that produced its values. We combine those complete policies using own reach. This eliminates finite seed sampling error for this construction. There is no repeated depth-two online tail search.')),
]


def figure():
    plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none'})
    fig=plt.figure(figsize=(16,10),facecolor='#f5f7fa')
    ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,16),ylim=(0,10));ax.axis('off')
    ax.text(.45,9.55,'ReBeL → Bluff Poker',fontsize=24,weight='bold',color='#172b42')
    ax.text(.45,9.17,'Promising shallow-search result. Scalable value learning remains the key test.',fontsize=12,color='#526277')
    for col,lane in enumerate(LANES):
        x=.45+col*5.15;w=4.8;color=lane['color']
        ax.text(x,8.65,lane['title'],fontsize=17,weight='bold',color=color)
        ax.text(x,8.3,lane['subtitle'],fontsize=10.5,color='#526277')
        for row,(title,sub,_) in enumerate(lane['boxes']):
            top=7.95-row*1.08
            ax.add_patch(FancyBboxPatch((x,top-.8),w,.8,boxstyle='round,pad=0.025,rounding_size=0.09',facecolor='white',edgecolor=color,linewidth=1.2))
            ax.text(x+.17,top-.27,title,fontsize=12,weight='bold',color='#172b42')
            ax.text(x+.17,top-.59,sub,fontsize=10.4,color='#526277')
            if row<3:ax.add_patch(FancyArrowPatch((x+w/2,top-.83),(x+w/2,top-1.04),arrowstyle='-|>',mutation_scale=11,color=color))
        ax.text(x+w-.04,3.72,'↺ repeat local search updates',ha='right',fontsize=10,color=color)
        for row,key in enumerate(('learn','play')):
            tag,title,_=lane[key];y=2.89-row*1.08
            ax.add_patch(FancyBboxPatch((x,y-.40),w,.86,boxstyle='round,pad=0.025,rounding_size=0.09',facecolor='#e9edf3',edgecolor='none'))
            ax.text(x+.17,y+.17,tag,fontsize=9,weight='bold',color=color)
            ax.text(x+.17,y-.12,title,fontsize=11,color='#172b42')
    ax.text(.45,.84,'Next: learn values on search-generated beliefs → preserve block handoffs → batch on-demand searches.',fontsize=13,weight='bold',color='#172b42')
    ax.text(.45,.43,'Oracle: 1.561% exact gap at 256 opening updates · 37.65 minutes · independently verified. This is not yet a scaling result.',fontsize=11,color='#526277')
    fig.savefig(DEST/'rebel_and_bluff_poker.png',dpi=150)
    fig.savefig(DEST/'rebel_and_bluff_poker.svg');plt.close(fig)


def interactive():
    details={};columns=[]
    for lane in LANES:
        cards=[]
        for i,(title,sub,detail) in enumerate(lane['boxes']):
            key=f"{lane['id']}-{i}";details[key]=dict(title=title,body=detail,lane=lane['title'],color=lane['color'])
            cards.append(f'<button class="card" data-key="{key}"><span class="number">{i+1}</span><strong>{html.escape(title)}</strong><span>{html.escape(sub)}</span></button>')
        cards.append('<div class="loop">↺ Repeat these search updates</div>')
        for name in ('learn','play'):
            tag,title,detail=lane[name];key=f"{lane['id']}-{name}"
            details[key]=dict(title=title,body=detail,lane=lane['title']+' · '+tag,color=lane['color'])
            cards.append(f'<button class="card branch" data-key="{key}"><small>{tag}</small><strong>{html.escape(title)}</strong></button>')
        columns.append(f'<section class="lane" style="--accent:{lane["color"]}"><h2>{lane["title"]}</h2><p class="subtitle">{lane["subtitle"]}</p>{"".join(cards)}</section>')
    template='''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ReBeL and Bluff Poker — an interactive map</title>
<style>
:root{font-family:Segoe UI,Arial,sans-serif;color:#172b42;background:#f5f7fa;font-size:16px}*{box-sizing:border-box}
body{margin:0}main{max-width:1420px;margin:auto;padding:32px 28px}h1{font-size:38px;letter-spacing:-1px;margin:0 0 10px}h2{margin:0;font-size:23px}h3{margin:0 0 9px}p{line-height:1.6}a{color:#285d92}
.intro{max-width:940px;color:#526277;margin:0 0 20px}.facts{display:flex;gap:18px;flex-wrap:wrap;margin:20px 0}.fact{background:#e7edf3;border-radius:10px;padding:12px 18px}.fact b{font-size:22px;margin-right:8px}.fact span{color:#526277}
.detail{border-left:5px solid #247a76;background:white;padding:17px 22px;border-radius:8px;margin:20px 0;min-height:130px;box-shadow:0 3px 16px #12263a08}.detail small{display:block;font-weight:700;margin-bottom:6px;color:#526277}.detail p{margin:0}.hint{font-size:14px;color:#526277}.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:23px}.lane h2{color:var(--accent)}.subtitle{font-size:14px;color:#526277;min-height:24px;margin:8px 0 19px}
.card{position:relative;display:block;width:100%;min-height:94px;background:white;border:1px solid #cbd5df;border-left:4px solid var(--accent);border-radius:9px;text-align:left;padding:15px 17px;margin:0 0 22px;font:inherit;color:inherit;cursor:pointer;box-shadow:0 2px 7px #12263a06;transition:background .12s,box-shadow .12s}
.card strong{display:block;font-size:16px;line-height:1.35;padding-right:19px;margin-bottom:7px}.card span:not(.number){display:block;color:#526277;font-size:14px;line-height:1.4}.card .number{position:absolute;right:12px;top:13px;color:var(--accent);font-size:12px;font-weight:bold}.card:not(.branch)::after{content:'↓';position:absolute;bottom:-22px;left:49%;color:var(--accent)}.card[data-selected=true]{background:#eef4fa;box-shadow:0 0 0 2px var(--accent)}button:hover{background:#f0f5fa}button:focus-visible{outline:3px solid #c86623;outline-offset:3px}.loop{text-align:center;color:var(--accent);font-size:13px;margin:-6px 0 21px}.branch{background:#e9edf3;border-color:transparent;min-height:90px;margin-bottom:13px}.branch small{display:block;font-size:11px;font-weight:700;letter-spacing:1px;color:var(--accent);margin-bottom:8px}
.next{display:grid;grid-template-columns:repeat(3,1fr);gap:22px;margin:26px 0}.next article{background:white;padding:22px;border-radius:10px}.next p{font-size:14px;margin-bottom:0;color:#526277}.belief{background:#172b42;color:#edf3fb;padding:23px;border-radius:10px;margin-top:25px}.belief p{margin:8px 0 0}.belief code{font-size:17px;color:#a8e4db}.belief small{display:block;margin-top:12px;line-height:1.6;color:#c8d4e4}footer{margin:25px 0;color:#526277;font-size:13px;line-height:1.8}footer a{margin-right:16px} @media(max-width:850px){.grid,.next{grid-template-columns:1fr}.subtitle{min-height:0}.detail{min-height:0}main{padding:22px 17px}h1{font-size:30px}.facts{gap:8px}.fact{padding:10px} .detail{position:static}}@media print{.detail,.hint{display:none}main{padding:0}.card{break-inside:avoid;box-shadow:none}body{background:white}.grid{gap:10px}.card strong{font-size:13px}.card span:not(.number){font-size:11px}}
</style></head><body><main>
<h1>ReBeL → Bluff Poker</h1>
<p class="intro">We have promising local search machinery. The next challenge is learning dependable continuation values, then using them in consistently deployed blocks. The oracle test establishes part of this story, not the whole scaling claim.</p>
<div class="facts"><div class="fact"><b>1.561%</b><span>final oracle gap</span></div><div class="fact"><b>256</b><span>opening updates</span></div><div class="fact"><b>37.65 min</b><span>construction</span></div><div class="fact"><b>99.58%</b><span>supplying values</span></div></div>
<p class="hint">Click a box to inspect it. Keyboard: Tab, then Enter. Columns B and C are different experiments.</p>
<aside class="detail" id="detail" aria-live="polite"><small id="detail-lane"></small><h3 id="detail-title"></h3><p id="detail-body"></p></aside>
<div class="grid">__COLUMNS__</div>
<section class="belief"><h2>When do we resolve again?</h2><p>Repeated depth two: <strong>solve 1–2 → play P1, P2 → solve 3–4 → play P1, P2 → …</strong></p><small>For P1 this is a fresh solve each turn. Depth four retains two decisions per player. The oracle diagnostic did something different: optimize the opening two moves, solve matching tails to the end, and combine the complete policies. It did not resolve depth two throughout the game.</small></section>
<section class="belief"><h2>The Bluff Poker belief state</h2><p><code>Pr(h₁,h₂ | public history) ∝ D[h₁,h₂] × x[h₁] × y[h₂]</code></p><small>D is the deal kernel. x and y track each player's own action likelihoods. After P1 acts, multiply x by P1's action probabilities; after P2 acts, update y. Card removal means either update can change both posterior hand marginals. The value provider sees these beliefs, not the two actual hidden hands.</small></section>
<section class="next"><article><h3>1 · Replace the oracle</h3><p>Fit search-generated PBS targets; hold out whole solve groups. Test the resulting policy gap. Add newly queried beliefs as search changes. Low random-data RMSE is insufficient.</p></article><article><h3>2 · Close the learning loop</h3><p>Sample beliefs from intermediate searches, collect new root targets and refit from replay. Keep the same block handoff contract. Demonstrate sustained improvement without early terminal teachers.</p></article><article><h3>3 · Scale local work</h3><p>Batch independent on-demand searches and leaf inference. Keep exact calls. Avoid whole-game policy materialization. Branching and hand counts still constrain local depth.</p></article></section>
<footer>Evidence through 4 November 2026. Final oracle gap independently verified with full CPU best responses; it is not a D1 proxy.<br>
<a href="../explainers/rebel_and_bluff_poker.md">Detailed explainer and code map</a><a href="rebel_and_bluff_poker.png">Downloadable overview</a><a href="pbs18_depth2_matched_oracle_20261103.png">Oracle convergence</a><br>
<a href="https://arxiv.org/html/2007.13544v2">ReBeL paper</a><a href="https://github.com/facebookresearch/rebel/blob/main/csrc/liars_dice/recursive_solving.cc">Reference training / deployment</a><a href="https://github.com/facebookresearch/rebel/blob/main/csrc/liars_dice/subgame_solving.cc">Reference local solver</a>
</footer></main><script>
const details=__DETAILS__;
function select(key){const d=details[key];document.getElementById('detail-lane').textContent=d.lane;document.getElementById('detail-title').textContent=d.title;document.getElementById('detail-body').textContent=d.body;document.getElementById('detail').style.borderColor=d.color;document.querySelectorAll('[data-key]').forEach(b=>{b.dataset.selected=String(b.dataset.key===key);b.setAttribute('aria-pressed',String(b.dataset.key===key));});}
document.querySelectorAll('[data-key]').forEach(b=>b.addEventListener('click',()=>{select(b.dataset.key);if(innerWidth<850)document.getElementById('detail').scrollIntoView({behavior:'smooth',block:'start'});}));select('oracle-2');
</script></body></html>'''
    (DEST/'rebel_and_bluff_poker.html').write_text(template.replace('__COLUMNS__',''.join(columns)).replace('__DETAILS__',json.dumps(details,ensure_ascii=False)),encoding='utf-8')


if __name__=='__main__':
    DEST.mkdir(parents=True,exist_ok=True);figure();interactive()
    print(json.dumps({'outputs':[str(DEST/f'rebel_and_bluff_poker.{ext}') for ext in ('html','png','svg')]}))
