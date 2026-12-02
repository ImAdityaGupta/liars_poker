"""Finish only the authorized G0 N=2 panel, preserving every other score."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import json
import signal
import subprocess
import sys
import time
import traceback
from scripts.control_pbs_frozen_matrix import ROOT,OUT
from scripts.control_pbs_leaf_study import atomic,identity,same,utc
from scripts import focus_pbs_frozen_matrix as focus


def read(p):return json.loads(p.read_text()) if p.exists() else {}


def schedule():
    return dict(version=3,g0_pairs=[],g0_prefixes=[2],g0_targets=[256],
        note='Only G0 versus minimum-raise twice then own D1 continues to 256/seat. All other panels are retained without top-ups. Small M-structure experiments follow.')


def pause():
    receipt=OUT/'n2_only_takeover.json'
    if receipt.exists():return read(receipt)
    old=read(OUT/'topup_supervisor.json');owner=old['supervisor'];child=old['child']
    assert same(owner) and 'scripts.topup_pbs_frozen_matrix' in owner['command']
    os.kill(owner['pid'],signal.SIGSTOP)
    assert same(child) and 'scripts.topup_pbs_frozen_matrix' in child['command']
    os.kill(child['pid'],signal.SIGSTOP)
    for _ in range(100):
        if all(identity(v['pid'])['state'] in ('T','t') for v in (owner,child)):break
        time.sleep(.05)
    else:raise RuntimeError('Old queue did not pause')
    info=dict(utc=utc(),owner=owner,child=child,matrix_digest=focus.digest_records(),
        status=read(OUT/'status.json'),schedule=schedule())
    atomic(receipt,info)
    old.update(state='superseded',schedule=schedule(),utc=utc());atomic(OUT/'topup_supervisor.json',old)
    return info


def launch():
    info=pause()
    assert focus.digest_records()==info['matrix_digest']
    for p in (info['owner'],info['child']):
        if same(p):
            assert identity(p['pid'])['state'] in ('T','t')
            os.kill(p['pid'],signal.SIGKILL)
    for _ in range(100):
        if not any(same(p) for p in (info['owner'],info['child'])):break
        time.sleep(.1)
    assert not any(same(p) for p in (info['owner'],info['child']))
    # Process identity can disappear before the kernel releases its flock.
    import fcntl
    with (OUT/'run.lock').open('a') as lock:
        for _ in range(300):
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                break
            except BlockingIOError:time.sleep(.1)
        else:raise RuntimeError('Previous queue still holds its run lock')
        fcntl.flock(lock,fcntl.LOCK_UN)
    env=dict(os.environ,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    with (OUT/'n2_only.log').open('a') as f:
        p=subprocess.Popen([sys.executable,'-u','-m','scripts.finish_pbs_g0_n2','--worker'],cwd=ROOT,
            env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
    atomic(OUT/'worker.json',dict(pid=p.pid,utc=utc(),module='scripts.finish_pbs_g0_n2'))
    atomic(OUT/'n2_only_worker.json',identity(p.pid));print(json.dumps(dict(pid=p.pid,schedule=schedule())))


def run():
    import fcntl
    import numpy as np
    import torch
    from scripts import run_pbs_frozen_matrix as q
    from scripts.pbs_sog_stable_d1 import StableActualD1
    from scripts.pbs_minraise_d1 import MinRaiseD1,path_details
    from scripts.pbs_sog_evaluation import play
    from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
    from scripts.run_pbs_minraise_d1 import records,summarize
    lock=(OUT/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert torch.cuda.is_available()
    q.manifest();Policies=focus.install_g0(q);q.PAIRS+=focus.G0_PAIRS
    original=q.publish
    def publish():
        original();d=q.read(OUT/'result.json');d.update(schedule=schedule(),
            g0_attackers=[read(focus.G0_OUT/f'refit/eval_4096/n{n}/result.json') for n in (0,1,2)],
            g0_precision=read(focus.G0_OUT/'precision/refit/result.json'))
        for r in d['pairs']:r['allocation']='retained; no more games'
        atomic(OUT/'result.json',d)
    q.publish=publish;q.CONTEXT.update(phase='G0 N=2 only',target=256,pair='G0 / minraise 2 then own D1')
    q.event(stage='loading_frozen_policies');publish();policies=Policies(q.event)
    players=policies['G0'];opponents=[MinRaiseD1(p,2,base=StableActualD1(p)) for p in players]
    class Controls(HybridRolloutControls):
        attacker_seat=-1
        def baselines(self,histories,joint,actual,probabilities,columns,legal,last,actor,defender):
            if actor==self.attacker_seat and all(int(h).bit_count()//2<2 for h in histories):
                assert bool(((probabilities>0).sum(-1)==1).all())
                return torch.zeros((*probabilities.shape,len(self.counts)),device=self.device,dtype=torch.float64)
            return super().baselines(histories,joint,actual,probabilities,columns,legal,last,actor,defender)
    control=Controls(policies.hybrid,policies.t,counts=(256,),seed=2026112400,inference_rows=16384)
    folder=focus.G0_OUT/'refit/eval_4096/n2';rows=[records(folder,s) for s in (0,1)]
    with torch.no_grad():
        for i in range(256):
            for seat in (0,1):
                if i<len(rows[seat]):continue
                q.event(stage='scoring_trajectory',prefix=2,seat=seat,completed=i)
                seed=2026112400+seat*1000003+i*1009
                control.generator.manual_seed(seed+70000000);control.attacker_seat=1-seat
                match=[opponents[seat],opponents[seat]];match[seat]=players[seat]
                started=time.perf_counter();before=players[seat].solves
                row=play(policies.d,policies.t,match,np.random.default_rng(seed),control=control,tracked=seat)
                assert np.isfinite(row['controlled']) and -1e-6<=row['score']<=1+1e-6
                row.update(seat=seat,index=i,seed=seed,seconds=time.perf_counter()-started,
                    new_solves=players[seat].solves-before,**path_details(row['actions'],seat,players[seat].opening,2))
                dest=folder/'records'/f'p{seat+1}_{i:07d}.json';assert not dest.exists();atomic(dest,row);rows[seat].append(row)
                scored=max(v for v in (16,32,64,128,192,256) if v<=min(map(len,rows)))
                result=summarize([r[:scored] for r in rows],256)
                result.update(prefix=2,scored_per_seat=scored,completed=list(map(len,rows)),utc=utc())
                atomic(folder/'result.json',result);publish()
    atomic(OUT/'n2_only_complete.json',dict(utc=utc(),target=256))
    q.CONTEXT.clear();q.event(stage='complete',note='G0 N=2 completed; other top-ups retired. M-structure study is next.');publish()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pause',action='store_true');p.add_argument('--launch',action='store_true')
    p.add_argument('--worker',action='store_true');a=p.parse_args()
    if a.pause:print(json.dumps(pause()))
    if a.launch:launch()
    if a.worker:
        try:run()
        except BaseException:
            from scripts import run_pbs_frozen_matrix as q
            q.event(stage='failed',error=traceback.format_exc());raise
