"""Export compact audit evidence, figures, and a small verified policy bundle.

Run on the PBS VM after the serial audit queue completes. No training/evaluation.
"""
import argparse,hashlib,json,tarfile
from pathlib import Path


def main(a):
    root=Path(a.root);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    evidence={};scores=[]
    for f in sorted(root.rglob('*')):
        if f.is_relative_to(out):continue
        if not f.is_file() or f.suffix not in ('.json','.jsonl'):continue
        if any(x in f.parts for x in ('reviews','labels','labels01','labels02','labels03')):continue
        if f.stat().st_size>4_000_000:continue
        try:
            rows=[json.loads(z) for z in f.read_text().splitlines()] if f.suffix=='.jsonl' else json.loads(f.read_text())
        except (ValueError,UnicodeDecodeError):continue
        rel=str(f.relative_to(root));evidence[rel]=rows
        if isinstance(rows,list):
            for row in rows:
                if isinstance(row,dict) and 'mode' in row and 'gap_percent' in row:
                    scores.append(dict(row,source=rel))
    (out/'evidence.json').write_text(json.dumps(evidence,indent=2))
    (out/'scores.json').write_text(json.dumps(scores,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'figure.facecolor':'white','axes.titleweight':'bold'})
    fig,axs=plt.subplots(2,2,figsize=(13,9),layout='constrained')
    def pick(source,updates=256,seeds=1):
        values=[z['gap_percent'] for z in scores if z['source']==source and z['updates']==updates and z['seeds']==seeds]
        return values[-1] if values else None
    ax=axs[0,0];depths=[2,4,6]
    gaps=[pick('capacity_rich/eval/events.jsonl'),pick('targeted/factorial_d4_t4/events.jsonl'),pick('targeted/factorial_d6_t4/events.jsonl')]
    ax.plot(depths,gaps,'o-',color='#086b8d',lw=2.5)
    for x,y in zip(depths,gaps):
        if y is not None:ax.annotate(f'{y:.3f}%',(x,y),xytext=(0,9),textcoords='offset points',ha='center')
    ax.set(title='Search depth matters more than generic RMSE',xlabel='Public actions in each local solve',ylabel='Exact whole-game gap (%)',yscale='log',xticks=depths)
    ax=axs[0,1]
    for depth,color in ((2,'#c46b29'),(4,'#086b8d')):
        base=pick('capacity_rich/eval/events.jsonl') if depth==2 else gaps[1]
        yy=[base]+[pick(f'targeted/round{r:02d}/{"eval" if depth==2 else "eval_depth4"}/events.jsonl') for r in range(1,5)]
        ax.plot(range(5),yy,'o-',label=f'Depth {depth}',color=color,lw=2)
    extra=[pick(f'targeted_depth4/round{r:02d}/eval_depth4/events.jsonl') for r in range(1,5)]
    extra=[v for v in extra if v is not None]
    if extra:
        ax.plot(range(4,5+len(extra)),[pick('targeted/round04/eval_depth4/events.jsonl')]+extra,'s--',color='#26936b',label='Depth 4: matched collection + acceptance')
    ax.set(title='Train on beliefs encountered inside search',xlabel='Refinement round',ylabel='Exact whole-game gap (%)',yscale='log')
    ax.xaxis.set_major_locator(mt.MaxNLocator(integer=True))
    ax.legend(fontsize=9)
    ax=axs[1,0]
    for source,label,col in [('audit/events.jsonl','Depth 2, original round03','#c46b29'),('sampled_rich_depth6/events.jsonl','Depth 6, rich model','#086b8d')]:
        rows=[z for z in scores if z['source']==source and z['mode']=='block_sample']
        if rows:ax.plot([z['seeds'] for z in rows],[z['gap_percent'] for z in rows],'o-',label=label,color=col)
    ax.set(title='Finite hidden-seed populations are different policies',xlabel='Private seeds in each player’s policy mixture',ylabel='Exact gap of finite mixture (%)',xscale='log',yscale='log')
    ax.set_xticks([1,2,4,8,16,32]);ax.xaxis.set_major_formatter(mt.ScalarFormatter());ax.legend(fontsize=9)
    ax=axs[1,1]
    names=['Zero leaves','Initial learned\nnetwork','Round03\nnetwork','Rich network']
    ys=[pick('low_gap_zero/events.jsonl'),pick('low_gap_round00/events.jsonl'),pick('low_gap_round03/events.jsonl'),gaps[2]]
    ax.bar(names,ys,color=['#b8c1cb','#6098ab','#317e97','#086b8d'])
    for i,y in enumerate(ys):
        if y is not None:ax.text(i,y*1.15,f'{y:.4f}%',ha='center',fontsize=9)
    ax.set(title='Depth-six control: learned values still matter',ylabel='Exact whole-game gap (%)',yscale='log',ylim=(.03,12))
    for ax in axs.flat:
        ax.grid(True,which='major',alpha=.25);ax.grid(True,which='minor',alpha=.1);ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(mt.LogLocator(base=10,subs=(1,2,5)))
        ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda x,pos:f'{x:g}'))
        ax.yaxis.set_minor_formatter(mt.NullFormatter())
    fig.suptitle('PBS18: diagnosing the plateau and recovering low exploitability',fontsize=16,fontweight='bold')
    fig.savefig(out/'pbs18_convergence_audit.png',dpi=180);plt.close(fig)
    print(json.dumps(dict(scores=len(scores),files=len(evidence),output=str(out))))
    if not a.bundle:return
    import torch
    candidates=[]
    for folder in ('verified_rich_depth6','verified_rich_depth6_long'):
        for f in (root/folder).glob('block_average_*.pt'):
            z=torch.load(f,map_location='cpu',weights_only=True)
            candidates.append((z['result']['gap_percent'],f))
    if not candidates:raise RuntimeError('No verified low-gap candidates')
    _,best=min(candidates)
    policies=[best,root/'capacity_rich/model.pt']
    sampled=root/'sampled_rich_depth6/block_sample_256.pt'
    if sampled.exists():policies.append(sampled)
    fits=[]
    for f in root.glob('targeted*/round*/eval_depth4/block_average_256.pt'):
        z=torch.load(f,map_location='cpu',weights_only=True);fits.append((z['result']['gap_percent'],f))
    if fits:
        _,f=min(fits);policies.extend([f,f.parent.parent/'fit/model.pt'])
    policies.extend(root.glob('verified_rich_depth6*/independent.json'))
    manifest=[dict(path=str(f.relative_to(root)),bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in policies]
    (out/'bundle_manifest.json').write_text(json.dumps(manifest,indent=2))
    archive=out/'pbs18_convergence_compact.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for f in policies:tar.add(f,arcname=str(f.relative_to(root)))
        for f in out.iterdir():
            if f!=archive and f.is_file():tar.add(f,arcname='report/'+f.name)
    print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest())))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='artifacts/pbs18_20261103')
    p.add_argument('--out',default='artifacts/pbs18_20261103/convergence_report');p.add_argument('--bundle',action='store_true')
    main(p.parse_args())
