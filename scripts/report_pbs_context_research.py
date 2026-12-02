"""Mirror small live research summaries to the experiment log, without GPU work."""
import argparse
import json
from pathlib import Path
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'docs/experiments/showdown_rank6/2026-11-26_18-00-00_systematic_pbs_continuation_architecture.md'
MARKER='<!-- LIVE_CONTEXT_RESEARCH -->'


def update():
    with urllib.request.urlopen('http://localhost:18113/api/context',timeout=15) as f:data=json.load(f)
    target=ROOT/'docs/data/pbs_context_research_20261126.json'
    tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2),encoding='utf8');tmp.replace(target)
    rows=['## Live research results','',f"Last mirrored {data['utc']}; stage **{data['status'].get('stage','waiting')}**.",'',
          data.get('queue',{}).get('note',''),'',
          '| Data / model | Fit update | Expanded posterior RMSE | Frontier posterior RMSE | Range-panel posterior RMSE | Fresh-data posterior RMSE | Range-sensitivity RMSE |',
          '|---|---:|---:|---:|---:|---:|---:|']
    def f(v):return f'{v:.4f}' if v is not None else 'pending'
    for tag,arms in data.get('fit',{}).items():
        for name,result in arms.items():
            b=result['best'];m=b['metrics'];r=m.get('range_panel',{})
            rows.append(f"| {tag} / {name} | {b['step']} | {f(m.get('expanded',{}).get('weighted_rmse'))} | {f(m['frontier']['weighted_rmse'])} | {f(r.get('weighted_rmse'))} | {f(m.get('fresh',{}).get('weighted_rmse'))} | {f(r.get('sensitivity_rmse'))} |")
    c=data.get('collection',{})
    rows+=['',f"Independent labels completed: {c.get('completed',0)} / {c.get('requested',256)}.",'']
    b=data.get('broader',{})
    rows += [f"Broader independent panel: {b.get('completed',0)} / {b.get('requested',1024)} labels.",'']
    for name,item in data.get('bayesian_fit',{}).items():
        best=item['best'];m=best['metrics']
        rows += [f"Two-sided leaf **{name}**, selected step {best['step']}: "+'; '.join(f"{k} posterior RMSE {v['weighted_rmse']:.5f}" for k,v in m.items())+'.','']
    if data.get('matched_bayesian'):
        rows += ['### Matched two-sided continuation screen','','Same MSE loss, sampling stream, learning rate and update budget. Auxiliary lower-bound loss is a separate factor. Seeds test fitting variability, not independent validation data.','',
                 '| Model / seed | Selected step | Frontier RMSE | Range-panel RMSE | Fresh-panel RMSE | Range sensitivity |',
                 '|---|---:|---:|---:|---:|---:|']
        for name,v in data['matched_bayesian'].items():
            b=v['best'];m=b['metrics']
            rows += [f"| {name} | {b['step']} | {f(m['frontier']['weighted_rmse'])} | {f(m['range_panel']['weighted_rmse'])} | {f(m['fresh']['weighted_rmse'])} | {f(m['range_panel']['sensitivity_rmse'])} |"]
    collection=data.get('dense_supervision',{})
    rows += ['','### Dense payoff supervision','',f"Collected {collection.get('completed',0)} / {collection.get('requested',512)} independently solved PBSs with full payoff targets.",'',
             '| Model / target | Selected update | Held-out vector RMSE | Encountered-range RMSE | Original-frontier RMSE |',
             '|---|---:|---:|---:|---:|']
    for name,v in data.get('dense_supervision_fit',{}).items():
        b=v['best'];rows += [f"| {name} | {b['step']} | {f(b['metrics']['weighted_rmse'])} | {f(b['encountered']['weighted_rmse'])} | {f(b['original_frontier']['weighted_rmse'])} |"]
    if data.get('dense_supervision_decisions'):
        rows += ['','### Matched supervision: local decisions','',
                 'Same 24 held-out roots and saved float32 teacher action values. Lower is better; this diagnostic can miss errors in mixing proportions.','',
                 '| Model | Roots | Mean action regret |','|---|---:|---:|']
        for name,v in data['dense_supervision_decisions']['summary'].items():
            rows += [f"| {name} | {v['roots']} | {v['mean_root_regret']:.6f} |"]
    if data.get('grafted_gap'):
        rows += ['','### Stronger local check: common teacher continuation','',
                 'Replace the first two plies of a larger teacher profile with each candidate, then compute both best responses in that larger restricted tree. The remaining teacher policy is fixed. These are local utility-unit gaps, **not whole-game exploitability**.','',
                 '| Model | Roots | Mean local gap |','|---|---:|---:|']
        for name,v in data['grafted_gap']['summary'].items():
            rows += [f"| {name} | {v['roots']} | {v['mean_gap']:.6f} |"]
    if data.get('supervision_audit'):
        rows += ['','### Saved-data loss-weighting audit','',
                 'Latest update from each matched arm. Matrix RMSE is weighted by the actual joint hand posterior. All models reuse the same exploratory validation histories.','',
                 '| Loss / model | Update | Train value RMSE | Held-out value RMSE | Held-out matrix RMSE |','|---|---:|---:|---:|---:|']
        for name,v in data['supervision_audit'].get('arms',{}).items():
            b=v['curve'][-1];m=b['metrics']
            rows += [f"| {name} | {b['step']} | {f(m['train']['weighted_rmse'])} | {f(m['valid']['weighted_rmse'])} | {f(m['valid']['matrix_posterior_rmse'])} |"]
    if data.get('density_collection'):
        c=data['density_collection']
        rows += ['','### Concentrated-data test','',f"Latest claim {c['last']}, actor {c['actor']+1}; {c['completed']} / 640 labels collected on one fixed {c['edges']:,}-edge teacher tree.",
                 '',c['caveat'],'',
                 '| Model / training PBSs | Selected update | Train RMSE | Held-out RMSE |','|---|---:|---:|---:|']
        for name,v in data.get('density_fit',{}).items():
            b=v['best'];m=b['metrics']
            rows += [f"| {name} | {b['step']} | {f(m['train']['weighted_rmse'])} | {f(m['valid']['weighted_rmse'])} |"]
        for name,v in {**data.get('multiaction_fit',{}).get('arms',{}),**data.get('routing_fit',{})}.items():
            b=v['best'];m=b['metrics']
            rows += [f"| {name} | {b['step']} | {f(m['train']['weighted_rmse'])} | {f(m['valid']['weighted_rmse'])} |"]
    if data.get('density_transfer'):
        transfer=data['density_transfer']
        rows += ['','### Fresh real-range transfer test','',
                 f"{transfer['roots']} real PBSs from histories outside the concentrated fitting range bank. Fresh 1,024-update teachers use the training-selected tree recipe. Predictive accuracy only; no new policy fit or whole-game score.",'',
                 '| Model | RMSE | Change vs original [paired 95% interval] |','|---|---:|---:|']
        for name,v in transfer['models'].items():
            ci=v['difference_ci95']
            rows += [f"| {name} | {f(v['metrics']['weighted_rmse'])} | {f(v['difference_vs_original'])} [{f(ci[0])}, {f(ci[1])}] |"]
    if data.get('small_game_extended'):
        rows += ['','### Longer fitting on the same data','',
                 'Checkpoint selection uses the 128 same-family validation PBSs. The fresh real-range set is reported as a diagnostic only. Earlier 8k artifacts are preserved.','',
                 '| Model | Fitting update | Training RMSE | Same-family validation RMSE | Fresh real-range RMSE |','|---|---:|---:|---:|---:|']
        for name,v in {**data['small_game_extended'],**data.get('small_game_actor_only',{})}.items():
            for b in v['curves']:
                m=b['metrics']
                rows += [f"| {name} | {b['step']} | {f(m['train']['weighted_rmse'])} | {f(m['valid']['weighted_rmse'])} | {f(m['fresh_real']['weighted_rmse'])} |"]
    if data.get('small_game_final'):
        rows += ['','### Final selected models, checked with 256 inner updates','',
                 '| Model | Fresh real-range RMSE | Acting-head RMSE | Opponent-head RMSE |','|---|---:|---:|---:|']
        for name,v in data['small_game_final']['models'].items():
            m=v['metrics'];rows += [f"| {name.removeprefix('extended/')} | {f(m['weighted_rmse'])} | {f(m['actor_rmse'])} | {f(m['other_rmse'])} |"]
    local=data.get('local',{}).get('summary',{})
    if local:
        rows+=['','### Held-out local decisions','','Root action regret against frozen deeper teacher action values; not whole-game exploitability.','',
               '| Model | Roots | Mean root action regret | Seconds |','|---|---:|---:|---:|']
        for name,v in local.items():rows.append(f"| {name} | {v['rows']} | {v['mean_root_regret']:.5f} | {v['seconds']:.1f} |")
    if data.get('policies'):
        rows+=['','### Two-ply policy screen','','All models share this deliberately cheaper opening. Comparisons with four-ply policies are not matched.','',
               '| Model / attacker | Games P1 / P2 | P1 win % [95% CI] | P2 win % [95% CI] | Gap pp [95% CI] |',
               '|---|---:|---:|---:|---:|']
        def score(v):return f"{v['win_percent']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]"
        for v in data['policies']:
            s=v['scores'];ci=v['gap_ci']
            rows.append(f"| {v['arm']} / N={v['prefix']} | {s['P1']['n']} / {s['P2']['n']} | {score(s['P1'])} | {score(s['P2'])} | {v['gap']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] |")
    text=REPORT.read_text(encoding='utf8').split(MARKER)[0].rstrip()+'\n\n'+MARKER+'\n\n'+'\n'.join(rows)+'\n'
    tmp=REPORT.with_suffix('.tmp');tmp.write_text(text,encoding='utf8');tmp.replace(REPORT)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        import os,subprocess,sys
        with (ROOT/'artifacts/context_report.log').open('a') as f:
            q=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--watch'],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=f,stderr=f,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0,start_new_session=os.name!='nt')
        print(q.pid);raise SystemExit
    while True:
        try:update()
        except Exception as e:
            print(type(e).__name__,str(e),flush=True)
            if not a.watch:raise
        if not a.watch:break
        time.sleep(45)
