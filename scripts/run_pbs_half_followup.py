"""Finite matched policy scores and equal-budget query-sampler diagnostics.

No production learner is resumed or modified. Completed arms are reusable;
intermediate cohort scores survive interruptions. All research requires CUDA.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, gc, hashlib, json, subprocess, sys, time, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs55_runtime import game55, Opponent55
from scripts.pbs_half_followup import make_model, coverage
from scripts.pbs_baseline_learning import HalfBroadSearch, HalfQueryTeacher
from scripts.pbs_protected_supervision import label_protected
from scripts.pbs_diverse_supervision import label_diverse
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
from scripts.run_pbs30 import atomic_json, save


REPORT = Path('docs/experiments/showdown_rank6/2026-11-15_12-14-35_5v5_half_mixture_matched_followup.md')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def publish(out, results):
    """Update only this study's generated section; preserve manual discussion."""
    marker = '<!-- LIVE FOLLOWUP RESULTS -->'
    text = REPORT.read_text(encoding='utf8') if REPORT.exists() else '# Matched half-mixture follow-up\n'
    lines = ['', marker, '', '## Measured results', '',
             'These are fixed-opponent win rates against hybrid152k, **not exploitability**.', '',
             '| Policy | P1 wins, 95% CI | P2 wins, 95% CI | Minutes |',
             '|---|---:|---:|---:|']
    for name, result in results.get('evaluations', {}).items():
        r = result['unit_4096']; cells = []
        for s in (0, 1):
            lo, hi = r['seat_ci95'][s]
            cells.append(f"{r['per_seat'][s]:.3f}% [{lo:.3f}, {hi:.3f}]")
        lines.append(f"| {name} | {' | '.join(cells)} | {result['seconds']/60:.1f} |")
    if not results.get('evaluations'):
        lines.append('| Pending | — | — | — |')
    lines += ['', '### Teacher sampling', '',
              'Same frozen queries, weights and teacher settings; nominal wall-time budget per arm.', '',
              '| Sampler | Total rows | Opening rows | Opening public histories | Opening `(last, actor)` groups | Largest opening group | Seconds |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for name, item in results.get('samplers', {}).items():
        c = item['coverage']; early = c['strata'][0]
        lines.append(f"| {name} | {c['rows']} | {early['rows']} | {early['histories']} | {early['keys']} | "
                     f"{100*early.get('largest_key_share',0):.1f}% | {item['stats']['seconds']:.1f} |")
    lines += ['', 'More groups is evidence of broader supervision, not yet evidence of a stronger trained policy.', '']
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text.split(marker)[0].rstrip()+'\n'+'\n'.join(lines), encoding='utf8')
    atomic_json(out/'results.json', results)
    if results.get('evaluations'):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        names = list(results['evaluations']); fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for seat, ax in enumerate(axes):
            rows = [results['evaluations'][n]['unit_4096'] for n in names]
            means = np.array([r['per_seat'][seat] for r in rows])
            ci = np.array([r['seat_ci95'][seat] for r in rows])
            ax.errorbar(means, np.arange(len(names)), xerr=np.stack((means-ci[:,0],ci[:,1]-means)),
                        fmt='o', capsize=5, color='#26648c')
            ax.set_yticks(np.arange(len(names)), names); ax.invert_yaxis()
            ax.set_title(f'P{seat+1} vs hybrid152k'); ax.set_xlabel('Win rate (%) · 95% CI')
            ax.axvline(50, color='#999999', ls='--', lw=1); ax.grid(axis='x', alpha=.25)
        fig.suptitle('Matched search: learned half-mixture correction vs zero correction')
        fig.tight_layout()
        path = Path('docs/figures/pbs_half_matched_followup_20261115.png')
        path.parent.mkdir(parents=True, exist_ok=True); fig.savefig(path, dpi=160); plt.close(fig)


@torch.no_grad()
def main(a):
    import fcntl
    from scripts.run_pbs_call_control_eval import assessment, corrected
    from scripts.run_pbs_call_depth_eval import summary
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    lock = Path('artifacts/pbs_dual_gpu.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert torch.cuda.is_available(), 'CUDA required; no CPU research fallback'
    assert Path('artifacts/pbs_strong_B_20261112/PAUSE').exists()
    assert (Path(a.source)/'PAUSE').exists(), 'Pause old learner before follow-up'
    torch.set_num_threads(1); torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    def log(**kw):
        event = dict(**kw, elapsed=time.perf_counter()-started,
                     utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        atomic_json(out/'status.json', event)
        with (out/'events.jsonl').open('a') as f: f.write(json.dumps(event)+'\n')
        print(json.dumps(event), flush=True)
    frozen = out/'frozen_model.pt'
    if not frozen.exists():
        candidates = sorted(Path(a.source).glob('model_r*.pt'))
        assert candidates, 'No completed model snapshot available'
        model = candidates[-1]
        saved = torch.load(model, map_location='cpu', weights_only=False)
        save(frozen, saved)
        atomic_json(out/'source_model.json', dict(path=str(model), sha256=digest(model), round=saved['round']))
    saved = torch.load(frozen, map_location='cpu', weights_only=False)
    tuning = saved['config'].get('batch_tuning', {})
    d, t, c = game55('cuda')
    def search(net, teacher=False):
        return HalfBroadSearch(d,t,net,refresh=4,batches=(8,16,64),adaptive=True,
            opening_updates=a.updates,deep_updates=a.updates,teacher=teacher,batch_tuning=tuning)
    manifest = dict(source=json.loads((out/'source_model.json').read_text()), args=vars(a),
        search='Four-ply opening; two early/middle; four at <=20 remaining raises; terminal <=12',
        updates=a.updates, refresh=4, seed=a.seed,
        sampling='Linear private pre-update iterate; average-policy belief handoff',
        controls='Independent auxiliary hybrid rollouts, 1024/4096; predeclared unit coefficients',
        frozen_sha256=digest(frozen), batch_tuning=tuning,
        teacher='1024 updates; four plies at <=28 raises, terminal512 at <=12',
        metric='Fixed-opponent win rate, not exploitability',
        source_sha256={p:digest(p) for p in [__file__,'scripts/pbs_half_followup.py','scripts/pbs_diverse_supervision.py',
            'scripts/pbs_baseline_learning.py','scripts/pbs_simple_leaf_search.py','scripts/pbs_broad_avg.py',
            'scripts/pbs69_claim_order_eval.py']})
    if (out/'manifest.json').exists():
        old=json.loads((out/'manifest.json').read_text())
        for k in ('args','frozen_sha256','source_sha256'): assert old[k]==manifest[k], ('Changed diagnostic',k)
    atomic_json(out/'manifest.json',manifest)
    results=json.loads((out/'results.json').read_text()) if (out/'results.json').exists() else dict(evaluations={},samplers={})
    # Verify removal of dense inference preserves the zero-residual policy.
    if not (out/'gpu_gate.json').exists():
        reference=make_model(d,t,c,saved)
        torch.nn.init.zeros_(reference.trunk[-1].weight);torch.nn.init.zeros_(reference.trunk[-1].bias)
        shortcut=make_model(d,t,c,saved,zero=True); checks=[]
        for last in (20,49):
            torch.manual_seed(a.seed+last)
            x=torch.rand((1,len(d)),device=d.device);x/=x.sum(1,keepdim=True)
            y=torch.rand_like(x);y/=y.sum(1,keepdim=True)
            policies=[]
            for net in (reference,shortcut):
                engine=search(net)
                result=engine.solve(last,0,x,y,16,draws=torch.tensor([12],device=d.device),values=True)
                policies.append({k:v.clone() for k,v in result.items() if isinstance(v,torch.Tensor)})
                engine.clear();del engine,result;gc.collect();torch.cuda.empty_cache()
            differences={k:float((policies[0][k]-policies[1][k]).abs().max()) for k in ('sampled_policy','belief_policy')}
            assert max(differences.values())==0, differences
            checks.append(dict(last=last,**differences));log(kind='zero_shortcut_gate',**checks[-1])
        atomic_json(out/'gpu_gate.json',dict(passed=True,checks=checks))
        del reference,shortcut;gc.collect();torch.cuda.empty_cache()
    # First learn whether correction itself helps under identical search.
    opponent=Opponent55(path='artifacts/reference_hybrid152k/average_policy');opponent.tag='hybrid152k'
    for name,zero in (('latest_correction',False),('zero_correction',True)):
        path=out/f'games_{name}.json'
        if path.exists(): record=json.loads(path.read_text())
        else:
            net=make_model(d,t,c,saved,zero=zero);engine=search(net)
            provider=HybridRolloutControls(opponent,t,counts=(1024,4096),seed=a.seed+500000003,
                                          action_chunk=256,inference_rows=65536)
            log(kind='evaluation_start',arm=name,round=saved['round'],total_per_seat=a.games)
            def progress(**kw): log(arm=name,**kw)
            def partial(value):
                atomic_json(out/f'partial_{name}.json',value)
                atomic_json(out/'evaluation_progress.json',dict(arm=name,**assessment(value,[1.,1.])))
            record=evaluate_claim_order(engine,opponent,a.games,progress,updates=a.updates,seed=a.seed,
                control_provider=provider,cohort_size=32,cohort_callback=partial)
            atomic_json(path,record)
            engine.clear();del engine,net,provider;gc.collect();torch.cuda.empty_cache()
        results['evaluations'][name]=assessment(record,[1.,1.]);publish(out,results)
        log(kind='evaluation_complete',arm=name,result=results['evaluations'][name])
    records=[json.loads((out/f'games_{n}.json').read_text()) for n in ('latest_correction','zero_correction')]
    results['paired_correction_minus_zero']=summary(corrected(records[0],[1.,1.])-corrected(records[1],[1.,1.]))
    del opponent;gc.collect();torch.cuda.empty_cache()
    # Freeze captured queries once, then compare the real wall-time tradeoff.
    capture_path=out/'frozen_capture.pt'
    if not capture_path.exists():
        source=Path(a.source)/'latest_capture.pt'
        capture=torch.load(source,map_location='cpu',weights_only=False)
        save(capture_path,dict(round=capture['round'],queries=capture['queries']))
    capture=torch.load(capture_path,map_location='cpu',weights_only=False);queries=capture['queries']
    atomic_json(out/'capture.json',dict(round=capture['round'],sha256=digest(capture_path),coverage=coverage(queries)))
    for name,first,cap in (('original',0,0),('breadth8',8,16),('breadth32',32,32)):
        if name in results['samplers']:continue
        net=make_model(d,t,c,saved);engine=search(net,teacher=True);teacher=HalfQueryTeacher(engine,1024,512)
        log(kind='sampler_start',arm=name,nominal_seconds=a.teacher_seconds)
        def progress(**kw):log(arm=name,**kw)
        if name=='original':
            labels,stats=label_protected(teacher,queries,progress,seconds=a.teacher_seconds,max_rows=4096,seed=a.seed+31)
        else:
            labels,stats=label_diverse(teacher,queries,progress,seconds=a.teacher_seconds,max_rows=4096,
                                      seed=a.seed+31,first_wave=first,max_batch=cap)
        assert labels is not None
        save(out/f'labels_{name}.pt',labels)
        results['samplers'][name]=dict(stats=stats,coverage=coverage(labels))
        teacher.clear();del teacher,engine,net,labels;gc.collect();torch.cuda.empty_cache()
        publish(out,results);log(kind='sampler_complete',arm=name,result=results['samplers'][name])
    publish(out,results);log(kind='complete',results=results)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs_half_followup_20261115')
    p.add_argument('--source',default='artifacts/pbs_half_learning_20261115')
    p.add_argument('--games',type=int,default=128);p.add_argument('--updates',type=int,default=512)
    p.add_argument('--teacher-seconds',type=float,default=300);p.add_argument('--seed',type=int,default=15151301)
    p.add_argument('--detach',action='store_true');a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.detach:
        with (out/'runner.log').open('a') as f:
            proc=subprocess.Popen([sys.executable,'-u',__file__,*[x for x in sys.argv[1:] if x!='--detach']],
                stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        atomic_json(out/'launch.json',dict(pid=proc.pid,args=vars(a)));print(json.dumps(dict(pid=proc.pid)));raise SystemExit
    try:main(a)
    except Exception:
        error=dict(kind='failed',error=traceback.format_exc(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'failed.json',error);atomic_json(out/'status.json',error);raise
