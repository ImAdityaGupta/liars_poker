"""Isolated saved-data fitting comparison; preserve/resume the live learner.

Compare the existing raw-payoff objective to projected Adam on the actual
bounded payoff matrices. Identical saved replay, starting deployed game, Adam
moments, minibatch sequence and update budget. No new self-play or D1 scores.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
LAB = ROOT/'artifacts/pbs_sog_learning_lab_20261121'
RUN = LAB/'matrix_cycles_richer_20261122'
OUT = LAB/'matrix_fit_review_20261122'


def proc(pid):
    path = Path(f'/proc/{pid}')
    return (path/'cmdline').read_bytes(), (path/'stat').read_text().rsplit(')', 1)[1].split()[0]


def watchdog(pid, owner):
    for _ in range(120):
        time.sleep(5)
        try:
            _, state = proc(owner)
            if state == 'Z':
                break
        except OSError:
            break
    try:
        cmd, _ = proc(pid)
        if b'run_pbs_sog_matrix_cycles.py' in cmd:
            os.kill(pid, signal.SIGCONT)
    except ProcessLookupError:
        pass


def main(args):
    import torch
    from scripts.benchmark_pbs_block_d1 import setup
    from scripts.pbs_sog_learning_lab import FitData, model
    from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
    from scripts.screen_pbs_sog_matrix_fit import metric

    OUT.mkdir(exist_ok=True)
    cmd, state = proc(args.worker_pid)
    assert b'run_pbs_sog_matrix_cycles.py' in cmd and RUN.name.encode() in cmd
    assert state not in ('T', 't', 'Z'), 'Do not take over another pause'
    paused = False
    guard = None
    result = dict(start_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                  worker_pid=args.worker_pid, arms={})
    try:
        guard = subprocess.Popen([sys.executable, __file__, '--watchdog', str(args.worker_pid), str(os.getpid())],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        os.kill(args.worker_pid, signal.SIGSTOP); paused = True
        print(json.dumps({'stage': 'worker_paused', 'pid': args.worker_pid}), flush=True)
        d, t, c = setup()
        initial = torch.load(RUN/'checkpoint.pt', map_location='cpu', weights_only=False)
        assert initial['cycle'] == 20, 'This probe freezes human cycle21'
        replay = initial['replay']
        labels = torch.load(RUN/'labels_20.pt', map_location='cpu', weights_only=False)
        new_keys = {r['key'] for r in labels}
        data = FitData(model(d,t,c,'small'), replay, build_features=False)
        reference = FitData(model(d,t,c,'small'), torch.load(LAB/'labels.pt', map_location='cpu', weights_only=False)[:1024], build_features=False)
        isfresh = torch.tensor([r['key'] in new_keys for r in replay], device=d.device)
        fresh_train, fresh_valid = data.train[isfresh[data.train]], data.valid[isfresh[data.valid]]
        result['source_cycle'] = initial['cycle']+1
        result['replay'] = len(replay)
        for arm in ('raw_existing', 'projected_payoff'):
            net = ChoiceMatrixValue(d,t)
            net.correction.data.copy_(initial['model']['correction'].to(d))
            deployed_before = (net.call_utility+net.correction).clamp(-1,1).detach().clone()
            if arm == 'projected_payoff':
                with torch.no_grad():
                    net.correction.copy_(deployed_before-net.call_utility)
            torch.testing.assert_close((net.call_utility+net.correction).clamp(-1,1), deployed_before, rtol=0, atol=0)
            del deployed_before
            opt = torch.optim.Adam(net.parameters(), lr=.003)
            opt.load_state_dict(copy.deepcopy(initial['optimizer']))
            torch.manual_seed(221120)
            curves = []
            tic = time.perf_counter()
            for step in range(args.steps+1):
                if step in (0,250,1000,2000,4000) or step == args.steps:
                    with torch.no_grad():
                        # Score the actual bounded model, for both arms.
                        row = dict(step=step, train=metric(net,data,data.train),
                            valid=metric(net,data,data.valid), fresh_valid=metric(net,data,fresh_valid),
                            original_valid=metric(net,reference,reference.valid), seconds=time.perf_counter()-tic)
                    curves.append(row)
                    print(json.dumps({'stage':'fit', 'arm':arm, **row}), flush=True)
                if step == args.steps:
                    break
                ix = torch.cat((fresh_train[torch.randint(len(fresh_train),(64,),device=d.device)],
                                data.train[torch.randint(len(data.train),(64,),device=d.device)]))
                raw = net.predict(data.last[ix],data.x[ix],data.y[ix],data.actor[ix],bounded=False)
                loss = (torch.nn.functional.smooth_l1_loss(raw,data.target[ix],reduction='none')*data.weights[ix]).sum(1).mean()
                loss = loss+.001*net.correction.square().mean()
                assert torch.isfinite(loss)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                if arm == 'projected_payoff':
                    with torch.no_grad():
                        net.correction.copy_((net.call_utility+net.correction).clamp(-1,1)-net.call_utility)
            result['arms'][arm] = curves
            torch.save(dict(model={'correction':net.correction.detach().cpu()}, arch='matrix_choice',
                source_cycle=21, diagnostic_only=True, arm=arm), OUT/(arm+'.pt'))
            (OUT/'fit_objective.json').write_text(json.dumps(result,indent=2,allow_nan=False))
            del net,opt
        result['complete'] = True
    finally:
        if paused:
            os.kill(args.worker_pid, signal.SIGCONT)
            result['resumed_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
            print(json.dumps({'stage':'worker_resumed','pid':args.worker_pid}), flush=True)
        if guard is not None:
            guard.terminate(); guard.wait(timeout=10)
        (OUT/'fit_objective.json').write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker-pid',type=int,default=274864)
    p.add_argument('--steps',type=int,default=2000);p.add_argument('--watchdog',type=int,nargs=2)
    a=p.parse_args()
    if a.watchdog:
        watchdog(*a.watchdog)
    else:
        main(a)
