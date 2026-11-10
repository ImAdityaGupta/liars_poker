"""Continue the PBS experiment after its owner exits; no Codex scheduler needed."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def main(args):
    root = Path(args.root)
    config_path = root / 'config.json'
    config = json.loads(config_path.read_text())
    plan_path = root / 'overnight_plan.json'
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
    else:
        plan = dict(started=time.time(), deadline=time.time()+args.hours*3600,
                    base_rounds=config['rounds'], max_round=args.max_round,
                    source_config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
                    stronger_search_updates=256, eval_seeds=config['eval_seeds'])
        write(plan_path, plan)
    if hashlib.sha256(config_path.read_bytes()).hexdigest() != plan['source_config_sha256']:
        raise RuntimeError('Base run config changed since queue creation')

    def status(kind, **fields):
        row = dict(kind=kind, time=time.time(), utc=datetime.now(timezone.utc).isoformat(),
                   deadline=plan['deadline'], **fields)
        write(root/'overnight_status.json', row)
        print(json.dumps(row), flush=True)

    def stop():
        return time.time() >= plan['deadline'] or (root/'STOP_OVERNIGHT').exists()

    if args.check_only:
        assert config['rounds'] == 3 and config['eval_seeds'] == 16
        assert (root/'round00/model.pt').exists()
        status('preflight_passed', config=config)
        return

    # The original launcher holds this same lock throughout training.
    with (root.parent/'owner.lock').open('a') as lock:
        while not stop():
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                status('waiting_for_original_run')
                time.sleep(30)
        if stop():
            status('window_finished'); return
        base_round = plan['base_rounds']
        if not (root/f'round{base_round:02d}/evaluation_complete.pt').exists():
            status('blocked_original_run_incomplete', original_status=json.loads((root/'status.json').read_text()))
            return

        import gc
        import torch
        from scripts.pbs18_core import ValueNet, game18
        from scripts.run_pbs18_iterative import (Collector, cat, evaluate_and_collect,
            fit, label_groups, metrics, record, save, supplement_search)
        a = argparse.Namespace(**config)
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.manual_seed(a.seed)
        d,t,c = game18('cuda')
        net = ValueNet(d,t,c,width=a.width,residual=True).cuda()
        validation = torch.load(root/'validation.pt', weights_only=True)

        # Fixed-model comparison: same seeds, depth and tail, four times the CFR updates.
        strong_root = root/'search256'
        if not (strong_root/f'round{base_round:02d}/evaluation_complete.pt').exists():
            status('stronger_search', round=base_round, updates=256)
            saved = torch.load(root/f'round{base_round:02d}/model.pt', map_location='cuda', weights_only=True)
            net.load_state_dict(saved['model']); net.eval()
            strong_args = argparse.Namespace(**config)
            strong_args.search_updates = 256
            (strong_root/f'round{base_round:02d}').mkdir(parents=True, exist_ok=True)
            write(strong_root/'comparison.json', dict(source=str(root/f'round{base_round:02d}/model.pt'),
                  changed='search_updates: 64 -> 256', seeds=a.eval_seeds))
            evaluate_and_collect(net,strong_args,strong_root,base_round,d,t)

        for round_id in range(base_round+1, plan['max_round']+1):
            if stop():
                status('window_finished', next_round=round_id); return
            if (root/f'round{round_id:02d}/evaluation_complete.pt').exists():
                continue
            status('refinement', round=round_id)
            saved = torch.load(root/f'round{round_id-1:02d}/model.pt', map_location='cuda', weights_only=True)
            net.load_state_dict(saved['model']); net.eval()
            training = torch.load(root/f'training{round_id-1:02d}.pt', weights_only=True)
            collector = evaluate_and_collect(net,a,root,round_id-1,d,t)
            requests_path = root/f'requests{round_id:02d}.pt'
            if requests_path.exists():
                requests = torch.load(requests_path, weights_only=False)
            else:
                supplement_search(net,collector,training,a,d,t,root,round_id)
                requests,coverage = collector.requests(a.add_per_group,a.seed+round_id*100003,training)
                save(requests_path,requests); write(requests_path.with_suffix('.json'),coverage)
            additions = label_groups(requests,root/f'labels{round_id:02d}',a,root,d,t)
            record(root,'fresh_distribution_error',round=round_id,metrics=metrics(net,additions))
            training = cat([training,additions]); save(root/f'training{round_id:02d}.pt',training)
            fit(net,training,validation,a,root,round_id)
            evaluate_and_collect(net,a,root,round_id,d,t)
            status('round_complete', round=round_id, training_states=len(training['x']))
            del training, additions, collector
            gc.collect(); torch.cuda.empty_cache()
        status('round_limit_reached')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='artifacts/pbs18_20261103/iterative')
    p.add_argument('--hours', type=float, default=8)
    p.add_argument('--max-round', type=int, default=12)
    p.add_argument('--check-only', action='store_true')
    args = p.parse_args()
    try:
        main(args)
    except Exception:
        write(Path(args.root)/'overnight_status.json',dict(kind='failed',time=time.time(),error=traceback.format_exc()))
        raise
