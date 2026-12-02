"""Narrow the saved matrix campaign, then score the alpha=0 handoff endpoint.

The original matrix scorer and policy fingerprints are immutable. This wrapper
changes scheduling only for existing pairs; new G0 work has a separate receipt.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import gc
import hashlib
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
from scripts.control_pbs_frozen_matrix import ROOT, LAB, OUT
from scripts.control_pbs_leaf_study import atomic, identity, same, utc

FOCUS = [('G100', 'G50'), ('C4', 'G100'), ('C4', 'G50'),
         ('C4', 'H152'), ('G100', 'A011'), ('G50', 'A011')]
G0_PAIRS = [('G0', p) for p in ('C4', 'G100', 'G50', 'H152')]
G0_OUT = LAB/'gadget_zero_20261126'


def read(p):
    return json.loads(p.read_text()) if p.exists() else {}


def digest_records():
    h = hashlib.sha256(); count = 0
    for p in sorted((OUT/'matches').rglob('records/p*.json')):
        data = p.read_bytes(); json.loads(data)
        h.update(str(p.relative_to(OUT)).encode()); h.update(data); count += 1
    return dict(count=count, sha256=h.hexdigest())


def pause():
    receipt = read(OUT/'focus_takeover.json')
    if receipt:
        assert receipt.get('paused')
        print(json.dumps(receipt)); return
    current = identity(read(OUT/'worker.json')['pid'])
    assert any(s in current['command'] for s in
               ('scripts.recover_pbs_frozen_matrix', 'scripts.run_pbs_frozen_matrix'))
    assert same(current)
    os.kill(current['pid'], signal.SIGSTOP)
    for _ in range(100):
        if identity(current['pid'])['state'] in ('T', 't'): break
        time.sleep(.05)
    else: raise RuntimeError('Matrix worker did not pause')
    receipt = dict(utc=utc(), old_worker=current, paused=True,
                   records=digest_records(), status=read(OUT/'status.json'),
                   note='Completed games and cached private opening rows retained. Unfinished games replay with the same seeds.')
    atomic(OUT/'focus_takeover.json', receipt)
    print(json.dumps(receipt))


def release():
    receipt = read(OUT/'focus_takeover.json'); assert receipt.get('paused')
    if receipt.get('released'): return
    assert digest_records() == receipt['records']
    old = receipt['old_worker']; assert same(old)
    assert identity(old['pid'])['state'] in ('T', 't')
    os.kill(old['pid'], signal.SIGKILL)
    for _ in range(200):
        if not same(old): break
        time.sleep(.05)
    else: raise RuntimeError('Old matrix worker did not exit')
    assert digest_records() == receipt['records']
    receipt.update(released=True, released_utc=utc())
    atomic(OUT/'focus_takeover.json', receipt)


def schedule():
    return dict(version=1, focus_pairs=FOCUS, focus_targets=[32, 64, 128],
                g0_pairs=G0_PAIRS, g0_prefixes=[0, 1, 2],
                g0_targets=[16, 32, 64, 128],
                note='Six selected existing pairs to 128/seat, then G0. All other existing pairs retained without further sampling. No C2 work.')


def install_g0(q):
    from scripts.pbs_match_policies import Policies, SPEC, sha
    from scripts.pbs_regularized_gadget import RegularizedSearch, RegularizedPolicy

    class FocusPolicies(Policies):
        def __getitem__(self, name):
            if name != 'G0' or name in self.players:
                return super().__getitem__(name)
            reference = self['G100']
            spec = SPEC['G100']; plan = reference[0].opening.plan
            search = RegularizedSearch(self.d, self.t, self.nets[str(spec['matrix'])],
                alpha=0., updates=1024, extra_edges=65536, passes=4,
                selection_updates=16,
                progress=lambda r:self.log(stage='later_search', policy='G0', **r))
            self.players[name] = [RegularizedPolicy(search, s, plan.block(s), max_blocks=32)
                                  for s in (0, 1)]
            return self.players[name]

    info = dict(version=1, name='G0', alpha=0.,
        opening=q.read(SPEC['G100']['opening']/'complete.json'),
        matrix_sha256=sha(SPEC['G100']['matrix']),
        later_updates=1024, later_extra_edges=65536, growth_stages=4, selection_updates=16,
        reference='Previous played average at the handoff anchor, before the last opponent reply',
        execution='commit to frontier',
        code={n:sha(ROOT/'scripts'/n) for n in
              ('pbs_regularized_gadget.py', 'focus_pbs_frozen_matrix.py',
               'pbs_sog_stable_d1.py', 'pbs_minraise_d1.py', 'pbs_sog_evaluation.py')})
    prior=read(G0_OUT/'manifest.json')
    if prior: assert prior == info, 'Frozen G0 recipe changed'
    else: atomic(G0_OUT/'manifest.json', info)
    for link, target in ((G0_OUT/'refitted_M.pt', SPEC['G100']['matrix']),
                         (G0_OUT/'refit/opening_4096', SPEC['G100']['opening'])):
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.exists(): assert link.resolve() == target.resolve()
        else: link.symlink_to(target, target_is_directory=target.is_dir())
    return FocusPolicies


def g0_smoke(policies, log):
    import torch
    if read(G0_OUT/'smoke.json').get('passed'): return
    reports=[]
    with torch.no_grad():
        for seat, player in enumerate(policies['G0']):
            plan=player.opening.plan
            # Pick a reachable public location outside the saved opening.
            hs=[h for h,n in plan.index.items() if h and int(plan.degrees[n])==0
                and h.bit_length()<policies.t.shape[-1]-13 and h.bit_count()%2==seat]
            if not hs:
                hs=[h|(1<<h.bit_length()) for h,n in plan.index.items() if h and
                    int(plan.degrees[n])==0 and h.bit_length()<policies.t.shape[-1]-14
                    and (h.bit_count()+1)%2==seat]
            h=min(hs, key=lambda z:(z.bit_length(), z)); started=time.perf_counter()
            value=player.tensor_probabilities([h], seat)
            assert torch.isfinite(value).all() and value.min()>=0
            torch.testing.assert_close(value.sum(-1), torch.ones_like(value.sum(-1)), atol=2e-6, rtol=2e-5)
            assert (value[:,:,1:h.bit_length()+1]==0).all()
            solves=player.solves
            torch.testing.assert_close(player.tensor_probabilities([h], seat), value, atol=0, rtol=0)
            assert player.solves==solves and player.block(h).metrics['gadget_alpha']==0
            reports.append(dict(seat=seat, history=str(h), seconds=time.perf_counter()-started))
    atomic(G0_OUT/'smoke.json', dict(passed=True, utc=utc(), reports=reports))
    log(stage='g0_smoke_complete', reports=reports)


def score_attackers(policies, target, q):
    import numpy as np
    import torch
    from scripts.pbs_sog_stable_d1 import StableActualD1
    from scripts.pbs_minraise_d1 import MinRaiseD1, path_details
    from scripts.pbs_sog_evaluation import play
    from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
    from scripts.run_pbs_minraise_d1 import records, summarize
    players=policies['G0']
    if not hasattr(policies, 'g0_attackers'):
        bases=[StableActualD1(p) for p in players]
        policies.g0_attackers={n:[MinRaiseD1(p,n,base=b) for p,b in zip(players,bases)] for n in (0,1,2)}
        class Controls(HybridRolloutControls):
            prefix=0; attacker_seat=-1
            def baselines(self,histories,joint,actual,probabilities,columns,legal,last,actor,defender):
                if actor==self.attacker_seat and all(int(h).bit_count()//2<self.prefix for h in histories):
                    assert bool(((probabilities>0).sum(-1)==1).all())
                    return torch.zeros((*probabilities.shape,len(self.counts)),device=self.device,dtype=torch.float64)
                return super().baselines(histories,joint,actual,probabilities,columns,legal,last,actor,defender)
        policies.g0_control=Controls(policies.hybrid,policies.t,counts=(256,),
            seed=2026112400,inference_rows=16384)
    control=policies.g0_control
    base=G0_OUT/'refit/eval_4096'
    rows={n:[records(base/f'n{n}',s) for s in (0,1)] for n in (0,1,2)}
    with torch.no_grad():
        for i in range(target):
            for n in (0,1,2):
                for seat in (0,1):
                    if i<len(rows[n][seat]): continue
                    q.CONTEXT.update(phase='G0 attackers',pair=f'G0 / minraise {n} then own D1',target=target)
                    q.event(stage='scoring_trajectory',prefix=n,seat=seat,completed=i)
                    seed=2026112400+seat*1000003+i*1009
                    control.generator.manual_seed(seed+70000000)
                    control.prefix,control.attacker_seat=n,1-seat
                    opponent=policies.g0_attackers[n][seat]
                    match=[opponent,opponent];match[seat]=players[seat]
                    started=time.perf_counter();before=players[seat].solves
                    row=play(policies.d,policies.t,match,np.random.default_rng(seed),control=control,tracked=seat)
                    assert np.isfinite(row['controlled']) and -1e-6<=row['score']<=1+1e-6
                    row.update(seat=seat,index=i,seed=seed,seconds=time.perf_counter()-started,
                        new_solves=players[seat].solves-before,
                        **path_details(row['actions'],seat,players[seat].opening,n))
                    dest=base/f'n{n}/records'/f'p{seat+1}_{i:07d}.json'
                    assert not dest.exists();atomic(dest,row);rows[n][seat].append(row)
                    complete=min(len(r) for r in rows[n])
                    scored=max((v for v in (16,32,64,128) if v<=complete),default=0)
                    result=summarize([r[:scored] for r in rows[n]],target)
                    result.update(prefix=n,scored_per_seat=scored,completed=[len(r) for r in rows[n]],utc=utc())
                    atomic(base/f'n{n}/result.json',result);q.publish()


def run():
    import fcntl
    import torch
    from scripts import run_pbs_frozen_matrix as q
    from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
    lock=(OUT/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    q.manifest()  # Original code, policies, seeds and scoring identities.
    assert q.read(OUT/'smoke.json').get('passed')
    original_pairs=list(q.PAIRS)
    Policies=install_g0(q)
    q.PAIRS=original_pairs+G0_PAIRS  # Appending keeps every old pair's seed ID.
    atomic(OUT/'focus_schedule.json',schedule())
    atomic(OUT/'worker.json',dict(pid=os.getpid(),utc=utc()))
    publish_original=q.publish
    def publish():
        rows=publish_original();data=q.read(OUT/'result.json')
        for row in data['pairs']:
            pair=(row['left'],row['right'])
            row['allocation']='G0 queued' if pair in G0_PAIRS else 'focused to 128/seat' if pair in FOCUS else 'retained; no more games'
        data['schedule']=schedule()
        data['g0_attackers']=[read(G0_OUT/f'refit/eval_4096/n{n}/result.json') for n in (0,1,2)]
        data['g0_precision']=read(G0_OUT/'precision/refit/result.json')
        atomic(OUT/'result.json',data);return rows
    q.publish=publish
    q.CONTEXT.update(phase='Focused matrix')
    q.event(stage='loading_frozen_policies');publish()
    policies=Policies(q.event)
    control=HybridRolloutControls(policies.hybrid,policies.t,counts=(256,1024),
        seed=261126,inference_rows=65536,action_chunk=256)
    legacy=None
    for target in (32,64,128):
        q.CONTEXT.update(target=target)
        for pair in FOCUS:
            if pair[1]=='A011':continue
            q.CONTEXT.update(pair=' / '.join(pair))
            for begin in range(0,target,32):
                tasks=[q.task(pair,s,i) for i in range(begin,min(begin+32,target)) for s in (0,1)
                       if not q.path(pair,s,i).exists()]
                if tasks:q.cohort(tasks,policies,control)
        q.CONTEXT.update(pair='G100 and G50 / A011')
        # Preserve EXACT cache key and seed mapping, including archived C2/C4.
        tasks=[q.task(pair,s,i) for pair in original_pairs[10:] for i in range(128) for s in (0,1)]
        eligible=[p for p in FOCUS if p[1]=='A011']
        missing=any(r['index']<target and (r['left'],r['right']) in eligible and
                    not q.path((r['left'],r['right']),r['seat'],r['index']).exists() for r in tasks)
        if missing:
            digest=hashlib.sha256(json.dumps(tasks,sort_keys=True).encode()).hexdigest()
            assert (OUT/'a011_opening_cache'/f'{digest}.pt.zst').exists(), 'Expected existing opening pool; refuse unnecessary rebuild'
            if legacy is None:legacy=policies.legacy()
            # Base setup changes matmul flags: preload before the legacy context.
            for name in ('G100','G50'):
                for player in policies[name]:player.opening.plan.p[player.seat]
            q.cohort(tasks,policies,control,legacy,target=target,eligible=eligible)
        q.event(stage='focused_checkpoint',target=target);publish()
    if legacy is not None:legacy.clear()
    del legacy;gc.collect();torch.cuda.empty_cache()
    q.CONTEXT.clear();q.CONTEXT.update(phase='G0 validation')
    q.event(stage='validating_g0');g0_smoke(policies,q.event)
    for target in (16,32,64,128):
        q.CONTEXT.update(phase='G0 matrix',target=target)
        for pair in G0_PAIRS:
            q.CONTEXT.update(pair=' / '.join(pair))
            for begin in range(0,target,32):
                tasks=[q.task(pair,s,i) for i in range(begin,min(begin+32,target)) for s in (0,1)
                       if not q.path(pair,s,i).exists()]
                if tasks:q.cohort(tasks,policies,control)
        score_attackers(policies,target,q)
        q.event(stage='g0_precision',target=target)
        # Preserve the previously validated exact-opening ordinary-D1 estimator.
        from scripts import rescore_pbs_refit_precision as precision
        precision.OUT=G0_OUT;precision.run('refit')
        publish()
    q.CONTEXT.clear();q.event(stage='complete',note='Focused matrix and G0 panels completed through 128/seat. No old queue resumes.')
    publish()


def launch():
    release()
    old=read(OUT/'worker.json')
    if old:
        try: assert not same(identity(old['pid'])), 'An evaluation worker is still active'
        except OSError: pass
    env=dict(os.environ,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    with (OUT/'worker.log').open('a') as f:
        p=subprocess.Popen([sys.executable,'-u','-m','scripts.focus_pbs_frozen_matrix','--worker'],
            cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
    atomic(OUT/'worker.json',dict(pid=p.pid,utc=utc()))
    atomic(OUT/'focus_schedule.json',schedule())
    print(json.dumps(dict(pid=p.pid,schedule=schedule())))


def validate():
    from scripts import run_pbs_frozen_matrix as q
    q.manifest()
    Policies=install_g0(q)
    policies=Policies(lambda **row:print(json.dumps(dict(utc=utc(),**row)),flush=True))
    g0_smoke(policies,policies.log)
    # No new expensive opening is needed for the remaining A011 samples.
    tasks=[q.task(pair,s,i) for pair in q.PAIRS[10:] for i in range(128) for s in (0,1)]
    digest=hashlib.sha256(json.dumps(tasks,sort_keys=True).encode()).hexdigest()
    cache=OUT/'a011_opening_cache'/f'{digest}.pt.zst'
    assert cache.exists() and q.read(cache.with_suffix('.json'))['sha256']==q.sha(cache)
    assert not any('C2' in p for p in FOCUS+G0_PAIRS)
    atomic(OUT/'focus_validation.json',dict(passed=True,utc=utc(),
        original_manifest_verified=True,a011_cache_verified=str(cache),
        g0=read(G0_OUT/'smoke.json')))
    print(json.dumps(dict(stage='focus_validation_passed')),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pause',action='store_true')
    p.add_argument('--release',action='store_true');p.add_argument('--launch',action='store_true')
    p.add_argument('--worker',action='store_true');p.add_argument('--validate',action='store_true');a=p.parse_args()
    if a.pause:pause()
    if a.release:release()
    if a.validate:validate()
    if a.launch:launch()
    if a.worker:
        try:run()
        except BaseException:
            from scripts import run_pbs_frozen_matrix as q
            q.event(stage='failed',error=traceback.format_exc());raise
