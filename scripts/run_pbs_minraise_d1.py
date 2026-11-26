"""Finite C4/C2/C1/C3 prefix-attacker study. Reuse openings; never construct them.

Atomic per-trajectory records make interruption/resume cheap. N=1/N=2 share
the same defender and D1 caches, but have separately identified score panels.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
LAB=ROOT/'artifacts/pbs_sog_learning_lab_20261121'
FIVE=LAB/'five_search_20261124'
OUT=LAB/'minraise_d1_20261125'
REPORT=ROOT/'docs/experiments/showdown_rank6/2026-11-25_02-00-00_minraise_prefix_attackers.md'
from scripts.control_pbs_leaf_study import atomic, utc


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def event(**kw):
    row=dict(utc=utc(),**kw)
    atomic(OUT/'status.json',row)
    with (OUT/'events.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)


def records(folder,seat):
    rows=[read(p) for p in sorted((folder/'records').glob(f'p{seat+1}_*.json'))]
    assert [r['index'] for r in rows] == list(range(len(rows)))
    return rows


def summarize(rows, target):
    import numpy as np
    from scripts.run_pbs_sog import stats
    scores={f'P{s+1}':stats([r['controlled'] for r in rows[s]]) if rows[s] else None for s in (0,1)}
    raw={f'P{s+1}':stats([r['score'] for r in rows[s]]) if rows[s] else None for s in (0,1)}
    r=dict(scores=scores,raw=raw,requested=target,complete=all(len(rs)>=target for rs in rows),
           seconds=sum(v.get('seconds',0) for rs in rows for v in rs),gap=None,gap_ci=None)
    if all(scores.values()):
        r['gap']=100-sum(v['win_percent'] for v in scores.values())
        if all(v['ci95'] for v in scores.values()):
            half=float(np.hypot(*[(v['ci95'][1]-v['ci95'][0])/2 for v in scores.values()]))
            r['gap_ci']=[r['gap']-half,r['gap']+half]
    r['paths']={f'P{s+1}':dict(n=len(rs),
        beyond_opening_percent=100*sum(v.get('outside_opening',False) for v in rs)/len(rs),
        prefix_completed_percent=100*sum(v.get('prefix_completed',False) for v in rs)/len(rs),
        mean_plies=float(np.mean([v['plies'] for v in rs])),
        ply_histogram=dict(Counter(v['plies'] for v in rs)),
        new_solves=sum(v.get('new_solves',0) for v in rs)) for s,rs in enumerate(rows) if rs}
    return r


def publish(candidate, turns, rows, target, baseline):
    from scripts.run_pbs_sog import stats
    r=summarize(rows,target)
    r.update(candidate=candidate,prefix=turns,utc=utc(),metric='minraise_prefix_then_actual_D1')
    # Coupled public RNG streams, but different induced paths; paired intervals
    # use the differences themselves, not a subtraction of marginal intervals.
    r['paired_vs_D1']={}
    for s in (0,1):
        pairs=list(zip(rows[s],baseline[s]))
        assert all(a['seed']==b['seed'] for a,b in pairs)
        if pairs:
            r['paired_vs_D1'][f'P{s+1}']=stats([a['controlled']-b['controlled'] for a,b in pairs])
    folder=OUT/candidate/f'n{turns}'
    atomic(folder/'result.json',r)
    all_results=[read(p) for p in sorted(OUT.glob('c*/n*/result.json'))]
    refs={name:read(OUT/name/'ordinary_d1.json') for name in dict.fromkeys(v['candidate'] for v in all_results)}
    atomic(OUT/'summary.json',dict(utc=utc(),panels=all_results,ordinary_d1=refs))
    write_report(all_results,refs)
    return r


def write_report(results,refs):
    def cell(v):
        if not v: return 'pending'
        c=v['ci95']
        return f"{v['win_percent']:.3f}%"+(f" [{c[0]:.3f}, {c[1]:.3f}]" if c else '')
    def line(name,n,r):
        p=r['scores'];ci=r.get('gap_ci');g=r.get('gap')
        gap='pending' if g is None else f'{g:.3f}'+(f' [{ci[0]:.3f}, {ci[1]:.3f}]' if ci else '')
        return f"| {name.split('_')[0].upper()} | {n} | {p['P1']['n'] if p['P1'] else 0} / {p['P2']['n'] if p['P2'] else 0} | {cell(p['P1'])} | {cell(p['P2'])} | {gap} |"
    text='\n\n## Live results\n\nUpdated '+utc()+'. Defender win rates; intervals cover sampling uncertainty.\n\n'
    text+='| Defender | Prefix | Trajectories P1 / P2 | P1 win [95% CI] | P2 win [95% CI] | Gap, pp [95% CI] |\n|---|---:|---:|---:|---:|---:|\n'
    for name in sorted(refs):
        if refs[name]: text+=line(name,'0 (saved D1)',refs[name])+'\n'
        for r in results:
            if r['candidate']==name: text+=line(name,r['prefix'],r)+'\n'
    text+='\n### Does the prefix reach later play?\n\n| Defender | Prefix | Seat | Beyond saved opening | Mean terminal ply | Prefix completed |\n|---|---:|---|---:|---:|---:|\n'
    for r in results:
        for seat,v in r['paths'].items():
            text+=f"| {r['candidate'].split('_')[0].upper()} | {r['prefix']} | {seat} | {v['beyond_opening_percent']:.1f}% | {v['mean_plies']:.2f} | {v['prefix_completed_percent']:.1f}% |\n"
    if REPORT.exists():
        old=REPORT.read_text(encoding='utf8').split('\n<!-- LIVE_RESULTS -->')[0]
        tmp=REPORT.with_suffix('.tmp')
        tmp.write_text(old+'\n<!-- LIVE_RESULTS -->'+text,encoding='utf8');tmp.replace(REPORT)


def score_candidate(a,number):
    import numpy as np
    import torch
    from scripts import run_pbs_five_search as base
    from scripts import run_pbs_c4_hybrid as loading
    from scripts.pbs_sog_committed import CommittedPolicy
    from scripts.pbs_sog_fast_choice import FastExplicitChoiceSearch
    from scripts.pbs_sog_evaluation import play
    from scripts.pbs_sog_stable_d1 import StableActualD1
    from scripts.pbs_minraise_d1 import MinRaiseD1,path_details
    from scripts.pbs55_runtime import Opponent55
    from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
    torch.set_num_threads(4)
    spec=base.SPECS[number-1];name=spec['name'];folder=OUT/name
    folder.mkdir(parents=True,exist_ok=True)
    event(stage='loading_saved_opening',candidate=name)
    d,t,c,net=base.setup()
    ident=base.plan_identity(spec,net,4096)
    # Native bounded-memory decompression, with every tensor hash verified.
    loading.OUT=OUT
    plan=loading.native_plan(FIVE/'openings'/spec['plan'],ident)
    manifest=dict(opening=ident,source_manifest=read(FIVE/name/'manifest.json'),
        attacker='minimum legal raise for first N attacker decisions, then StableActualD1',
        prefixes=[1,2],later_updates=512,later_edges=spec['later'],
        code=hashlib.sha256((ROOT/'scripts/pbs_minraise_d1.py').read_bytes()).hexdigest(),
        evaluator='existing integrated-hand play; hybrid256 coefficient1',seed=2026112400)
    old=read(folder/'manifest.json')
    if old: assert old==manifest,'Changed policy/attacker identity'
    else: atomic(folder/'manifest.json',manifest)
    search=FastExplicitChoiceSearch(d,t,net,updates=512,extra_edges=spec['later'])
    policies=[CommittedPolicy(search,s,plan.block(s),max_blocks=128) for s in (0,1)]
    d1=[StableActualD1(p) for p in policies]
    attackers={n:[MinRaiseD1(p,n,base=b) for p,b in zip(policies,d1)] for n in (1,2)}
    class PrefixControls(HybridRolloutControls):
        prefix=0
        attacker_seat=-1

        def baselines(self,histories,joint,actual,probabilities,columns,legal,last,actor,defender):
            if actor==self.attacker_seat and all(int(h).bit_count()//2<self.prefix for h in histories):
                # A single forced action has exactly zero action-control term.
                # No auxiliary hybrid rollout can reduce variance here.
                assert bool(((probabilities>0).sum(-1)==1).all())
                return torch.zeros((*probabilities.shape,len(self.counts)),device=self.device,dtype=torch.float64)
            return super().baselines(histories,joint,actual,probabilities,columns,legal,last,actor,defender)

    controls=PrefixControls(Opponent55(ROOT/'artifacts/reference_hybrid152k/average_policy'),
                                    t,counts=(256,),seed=2026112400,inference_rows=16384)
    baseline=[[dict(r,**path_details(r['actions'],s,policies[s].opening,0))
               for r in records(FIVE/name,s)] for s in (0,1)]
    atomic(folder/'ordinary_d1.json',summarize(baseline,0))
    histories={n:[records(folder/f'n{n}',s) for s in (0,1)] for n in (1,2)}
    if a.validate:
        checks=[]
        for s in (0,1):
            # Exact N=0 probability parity on saved opening histories, both seats.
            hs=[0] if s==1 else [1,1<<min(5,t.shape[-1]-1)]
            zero=MinRaiseD1(policies[s],0,base=d1[s])
            torch.testing.assert_close(zero.tensor_probabilities(hs,1-s),
                                       d1[s].tensor_probabilities(hs,1-s),rtol=0,atol=0)
            # Whole trajectory replay with exactly the historical scorer/control.
            seed=2026112400+s*1000003
            controls.generator.manual_seed(seed+70000000)
            players=[zero,zero];players[s]=policies[s]
            row=play(d,t,players,np.random.default_rng(seed),control=controls,tracked=s)
            assert row['actions']==baseline[s][0]['actions']
            assert abs(row['score']-baseline[s][0]['score'])<2e-6
            assert abs(row['controlled']-baseline[s][0]['controlled'])<2e-5
            checks.append(dict(seat=s,score_delta=row['score']-baseline[s][0]['score'],
                               controlled_delta=row['controlled']-baseline[s][0]['controlled']))
        atomic(folder/'validation.json',dict(passed=True,checks=checks,utc=utc()))
    else:
        assert read(folder/'validation.json').get('passed'),'Run the parity smoke first'
    with torch.no_grad():
        for i in range(min(len(rs) for h in histories.values() for rs in h),a.games):
            for n in (1,2):
                for s in (0,1):
                    if i<len(histories[n][s]): continue
                    assert i==len(histories[n][s])
                    seed=2026112400+s*1000003+i*1009
                    controls.generator.manual_seed(seed+70000000)
                    controls.prefix=n;controls.attacker_seat=1-s
                    players=[attackers[n][s],attackers[n][s]];players[s]=policies[s]
                    event(stage='scoring_trajectory',candidate=name,prefix=n,seat=s,
                          completed=i,requested=a.games)
                    began=time.perf_counter();before=policies[s].solves;control_before=controls.seconds
                    row=play(d,t,players,np.random.default_rng(seed),control=controls,tracked=s)
                    assert np.isfinite(row['controlled']) and -1e-6<=row['score']<=1+1e-6
                    row.update(seat=s,index=i,seed=seed,seconds=time.perf_counter()-began,
                               new_solves=policies[s].solves-before,
                               control_seconds=controls.seconds-control_before,
                               **path_details(row['actions'],s,policies[s].opening,n))
                    atomic(folder/f'n{n}'/'records'/f'p{s+1}_{i:07d}.json',row)
                    histories[n][s].append(row)
                    result=publish(name,n,histories[n],a.games,baseline)
                    event(stage='evaluation',candidate=name,prefix=n,seat=s,completed=i+1,
                          requested=a.games,last_seconds=row['seconds'],gap=result['gap'],
                          scores=result['scores'])
    event(stage='candidate_complete',candidate=name,requested=a.games)


NAMES={1:'c1_commit256k',2:'c2_uniform4',3:'c3_later64k',4:'c4_uniform4_plus1m'}


def panel_complete(number,target):
    return all(len(records(OUT/NAMES[number]/f'n{n}',s))>=target for n in (1,2) for s in (0,1))


def main(a):
    OUT.mkdir(parents=True,exist_ok=True)
    if a.launch:
        from scripts.control_pbs_leaf_study import identity, same
        old=read(OUT/'launch.json')
        adopted=None
        if old and same(old['process']):
            if not a.adopt_current: raise RuntimeError('This study is already running')
            import signal
            owner=old['process']
            assert 'scripts.run_pbs_minraise_d1' in owner['command'] and '--worker' not in owner['command']
            os.kill(owner['pid'],signal.SIGSTOP)
            try:
                children=Path(f"/proc/{owner['pid']}/task/{owner['pid']}/children").read_text().split()
                assert len(children)<=1,'Unexpected worker layout'
                child=identity(int(children[0])) if children else None
                if child:
                    assert 'scripts.run_pbs_minraise_d1' in child['command'] and '--worker' in child['command']
                adopted=OUT/f"adopt_{owner['pid']}.json"
                atomic(adopted,dict(previous=owner,child=child,utc=utc()))
                # Retire only the scheduler. Its live worker keeps all caches and
                # finishes its current panel. SIGTERM has no child-killing handler.
                os.kill(owner['pid'],signal.SIGTERM)
                os.kill(owner['pid'],signal.SIGCONT)
                for _ in range(100):
                    if not same(owner): break
                    time.sleep(.05)
                else: raise RuntimeError('Previous scheduler did not release its lock')
            except BaseException:
                if same(owner): os.kill(owner['pid'],signal.SIGCONT)
                raise
        command=[sys.executable,'-u','-m','scripts.run_pbs_minraise_d1',
                 '--games',str(a.games),'--candidates',*map(str,a.candidates)]
        if a.validate: command.append('--validate')
        if adopted: command+=['--adopt',str(adopted)]
        with (OUT/'run.log').open('a') as f:
            child=subprocess.Popen(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL,start_new_session=True)
        time.sleep(.1)
        receipt=dict(process=identity(child.pid),command=command,utc=utc())
        atomic(OUT/'launch.json',receipt);print(json.dumps(receipt));return
    if a.worker:
        score_candidate(a,a.candidates[0]);return
    import fcntl
    lock=(OUT/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if a.adopt:
        from scripts.control_pbs_leaf_study import same
        child=read(Path(a.adopt)).get('child')
        atomic(OUT/'queue.json',dict(stage='adopting_live_worker',child=child,
            candidates=a.candidates,targets=[32,a.games],utc=utc()))
        while child and same(child): time.sleep(2)
    active=read(LAB/'dashboard_active.json')
    active.update(phase='studies',study=OUT.name,study_description='Min-raise 1 or 2 attacker decisions, then D1; C4/C2/C1/C3.')
    atomic(LAB/'dashboard_active.json',active)
    # Get moderate precision on every candidate before the longer top-up pass.
    targets=[a.games] if a.validate else sorted(set([min(32,a.games),a.games]))
    for target in targets:
        for number in a.candidates:
            if panel_complete(number,target): continue
            command=[sys.executable,'-u','-m','scripts.run_pbs_minraise_d1','--worker',
                     '--games',str(target),'--candidates',str(number)]
            if a.validate or not read(OUT/NAMES[number]/'validation.json').get('passed'):
                command.append('--validate')
            atomic(OUT/'queue.json',dict(stage='running',candidate=number,target=target,
                candidates=a.candidates,targets=targets,utc=utc()))
            subprocess.run(command,cwd=ROOT,check=True)
    atomic(OUT/'queue.json',dict(stage='complete',candidates=a.candidates,targets=targets,utc=utc()))
    event(stage='complete',requested=a.games,candidates=a.candidates)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--games',type=int,default=128)
    p.add_argument('--candidates',nargs='+',type=int,choices=[1,2,3,4],default=[4,2,1,3])
    p.add_argument('--validate',action='store_true');p.add_argument('--launch',action='store_true')
    p.add_argument('--worker',action='store_true')
    p.add_argument('--adopt-current',action='store_true');p.add_argument('--adopt')
    a=p.parse_args()
    try: main(a)
    except BaseException:
        OUT.mkdir(parents=True,exist_ok=True)
        event(stage='failed',error=traceback.format_exc());raise
