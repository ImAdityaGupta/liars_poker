"""Three-hour refresh4 self-play branch; frozen hybrid74k only for evaluation."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import copy
import gc
import hashlib
import json
import shutil
import sys
import time
import traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55, Opponent55
from scripts.pbs55_bounded_value import BoundedCompactValue
from scripts.pbs_leaf_refresh import RefreshSearch, RefreshEngine
from scripts.pbs_two_action import TwoActionEngine
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs55_mixed_collection import collect, deepen_targets
from scripts.pbs55_weighted_learning import fit_weighted
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.pbs55_refresh_learning_support import evaluation_record, next_episodes, quick_due
from scripts.run_pbs30 import atomic_json, save


def sha256(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


@torch.no_grad()
def training_gates(d, t, net):
    records = []
    for actor in (0, 1):
        tree = SharedMassTree(d, t, 35, actor, depth=2)
        x = torch.rand(2, len(d), device=d.device); x /= x.sum(1, keepdim=True)
        y = torch.rand_like(x); y /= y.sum(1, keepdim=True)
        draws = torch.tensor([7, 29], device=d.device)
        original = TwoActionEngine(tree, net, 2, values=True)
        control = RefreshEngine(tree, net, 2, values=True, refresh=1)
        a, b = original.run(x, y, 32, draws, trace=True), control.run(x, y, 32, draws, trace=True)
        for av, bv in zip(a['values'], b['values']): torch.testing.assert_close(av, bv, rtol=0, atol=0)
        torch.testing.assert_close(a['trace'], b['trace'], rtol=0, atol=0)
        del original, control, a, b
        cached = RefreshEngine(tree, net, 2, values=True, refresh=4)
        eager = RefreshEngine(tree, net, 2, values=True, refresh=4, graph=False)
        a, b = cached.run(x, y, 32, draws, trace=True), eager.run(x, y, 32, draws, trace=True)
        for av, bv in zip(a['values'], b['values']):
            torch.testing.assert_close(av, bv, rtol=0, atol=0)
            assert torch.isfinite(av).all() and av.abs().max() <= 1.0001
        torch.testing.assert_close(a['trace'], b['trace'], rtol=0, atol=0)
        records.append(dict(actor=actor, refresh1_targets_bitwise=True, refresh4_graph_eager_bitwise=True))
        del cached, eager, a, b, tree
        gc.collect(); torch.cuda.empty_cache()
    return records


def main(a):
    import fcntl
    out, parent = Path(a.out), Path(a.parent)
    out.mkdir(parents=True, exist_ok=True)
    reference_dir = Path('artifacts/pbs55_leaf_refresh_round49_20261107')
    reference_config = json.loads((reference_dir/'config.json').read_text())
    baseline = [json.loads((reference_dir/'refresh4_updates4096'/f'pool_{i:03d}.json').read_text()) for i in range(4)]
    for i, r in enumerate(baseline):
        assert r['complete'] and r['updates'] == 4096 and r['leaf_refresh'] == 4
        assert r['games_per_seat'] == 128 and r['seed'] == reference_config['pool_seeds'][i]
    coefficients = reference_config['coefficients']
    config = dict(**vars(a), architecture='compact616_bounded_width512', starting_round=49,
        source_model=str(parent/'round0049.pt'), model_sha256=reference_config['sha256'],
        optimizer_source=str(parent/'checkpoint.pt'), optimizer_source_round=50,
        initialization='Exact round49 weights; warm Adam moments from rolling round50; replay42–49. Not an exact round49 resume.',
        ordinary_updates=2048, strong_updates=6144, training_refresh=4,
        batches=[16, 32, 64], adaptive_training_batches=True,
        evaluation_updates=4096, evaluation_refresh=4, evaluation_batches=[8, 8, 8],
        fit_updates=3000, fit_batch=1024, loss='huber', lr=3e-5, hand_coverage_floor=.1,
        replay_rounds=8, exploration=.25, teacher_updates=1024,
        teacher='Existing deeper full-action teachers, fresh leaves each update; max32 roots and min(150s,25% collection)',
        quick_training_minutes=[45, 90], quick_games_per_seat=128, final_games_per_seat=512,
        training_minutes=145, baseline=str(reference_dir),
        training='Self-play only; hybrid74k only used in evaluation',
        stopping='Around3h including final evaluation; finish complete round, save, leave VM running')
    if (out/'config.json').exists(): assert json.loads((out/'config.json').read_text()) == config
    atomic_json(out/'config.json', config)
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert (parent/'PAUSE').exists() and json.loads((parent/'status.json').read_text())['kind'] == 'paused'
        assert sha256(parent/'round0049.pt') == config['model_sha256']
        torch.set_num_threads(1); torch.manual_seed(a.seed)
        torch.use_deterministic_algorithms(True); torch.set_float32_matmul_precision('high')
        d, t, c = game55('cuda'); net = BoundedCompactValue(d, t, c).to(d.device).eval()
        opt = torch.optim.Adam(net.parameters(), lr=3e-5)
        checkpoint = out/'checkpoint.pt'
        if checkpoint.exists():
            z = torch.load(checkpoint, map_location='cpu', weights_only=False)
            net.load_state_dict(z['model']); opt.load_state_dict(z['optimizer'])
            active, replay, history, evaluations = z['active'], z['replay'], z['history'], z['evaluations']
            episodes, done_quick, gates = z['episodes'], z['done_quick'], z['gates']
        else:
            z = torch.load(parent/'checkpoint.pt', map_location='cpu', weights_only=False)
            assert z['active']['round'] == 50
            assert z['recipe']['selected']['loss_kind'] == 'huber' and z['recipe']['selected']['lr'] == 3e-5
            opt.load_state_dict(z['optimizer'])
            snapshot = torch.load(parent/'round0049.pt', map_location='cpu', weights_only=False)
            assert snapshot['round'] == 49 and snapshot['architecture'] == 'compact616_bounded'
            net.load_state_dict(snapshot['model'])
            replay = [torch.load(parent/f'targets{r:04d}.pt', map_location='cpu', weights_only=False) for r in range(42, 50)]
            active = dict(round=49, training_seconds=0., evaluation_seconds=0., elapsed_seconds=0.,
                          targets=0, accepted_rounds=0, rejected_streak=0)
            episodes, done_quick, gates = 512, [], None
            history = []
            b = evaluation_record(baseline, baseline, coefficients, 49, 'start (reused)', 0., 0)
            b['seconds'] = 0.; b['reused_evaluation_seconds'] = sum(r['seconds'] for r in baseline)
            evaluations = [b]
            atomic_json(out/'initialization.json', dict(model_sha256=config['model_sha256'],
                optimizer_source_round=50, replay_rounds=list(range(42,50)),
                note=config['initialization'], optimizer_steps=[float(s['step']) for s in opt.state.values()]))
            del snapshot
        del z
        if active.get('completed'):
            print('Completed branch; nothing to restart.', flush=True); return
        start = time.perf_counter(); prior_elapsed = active['elapsed_seconds']
        def elapsed(): return prior_elapsed+time.perf_counter()-start
        def log(**kw):
            event = {**active, **kw, 'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
            atomic_json(out/'status.json', event)
            with (out/'events.jsonl').open('a') as f: f.write(json.dumps(event)+'\n')
            print(json.dumps(event), flush=True)
        def persist():
            active['elapsed_seconds'] = elapsed()
            save(checkpoint, dict(model=net.state_dict(), optimizer=opt.state_dict(), replay=replay,
                active=active, history=history, evaluations=evaluations, episodes=episodes,
                done_quick=done_quick, gates=gates, config=config))
            atomic_json(out/'summary.json', dict(config=config, active=active, training=history, evaluations=evaluations))
            atomic_json(out/'precision_queue.json', dict(note=
                'Refresh4 self-play:2048 ordinary /6144 opening and rotating quarter; existing deeper teachers. '
                'Fixed4096/refresh4 evaluations:128/seat after45 and90 training minutes, final512/seat. '
                '145 training minutes; about3h total, finish current round. Baseline round49 reused. '
                'Adam moments warm-start from saved round50; no hybrid training data.'))
        log(kind='refresh_learning_start', configuration=config)
        train_search = RefreshSearch(d, t, net, refresh=4, batches=(16,32,64), adaptive=True)
        if gates is None:
            log(kind='training_value_gates')
            checks = training_gates(d, t, net)
            # Small end-to-end collection/fitting smoke, restored before branch.
            model_state, opt_state = copy.deepcopy(net.state_dict()), copy.deepcopy(opt.state_dict())
            fresh, col = collect(train_search, 32, 64, log, strong_updates=128)
            train_search.clear()
            assert len(fresh['last']) and all(torch.isfinite(fresh[k]).all() for k in ('x','y','v0','v1'))
            fit = fit_weighted(net, opt, (replay+[fresh])[-8:], steps=100, lr=3e-5, loss_kind='huber', log=log)
            net.load_state_dict(model_state); opt.load_state_dict(opt_state); net.eval()
            gates = dict(passed=True, cuda=checks, smoke_collection=col, smoke_fit=fit,
                         smoke_restored=True)
            atomic_json(out/'gates.json', gates)
            del model_state, opt_state, fresh
            gc.collect(); torch.cuda.empty_cache()
            log(kind='training_gates_passed', checks=checks)
        persist()

        def assess(label, pools):
            if any(r['round'] == active['round'] and r['label'] == label for r in evaluations): return
            train_search.clear(); gc.collect(); torch.cuda.empty_cache()
            saved_cpu, saved_cuda = torch.get_rng_state(), torch.cuda.get_rng_state()
            search = RefreshSearch(d, t, net, refresh=4, batches=(8,8,8)); opponent = Opponent55()
            folder = out/f'eval_r{active["round"]:04d}_{label}'; folder.mkdir(exist_ok=True)
            rows = []; began = time.perf_counter()
            log(kind='evaluation_start', label=label, updates=4096, games_per_seat=pools*128)
            try:
                for pool in range(pools):
                    path = folder/f'pool_{pool:03d}.json'
                    if path.exists(): r = json.loads(path.read_text())
                    else:
                        r = evaluate_claim_order(search, opponent, 128, log, updates=4096,
                            seed=reference_config['pool_seeds'][pool], coefficients=coefficients)
                        r.update(leaf_refresh=4, model_round=active['round'])
                        atomic_json(path, r)
                    assert r['complete'] and r['model_round'] == active['round']
                    assert r['seed'] == reference_config['pool_seeds'][pool]
                    rows.append(r); search.clear()
                    interim = evaluation_record(rows, baseline, coefficients, active['round'], label,
                                                active['training_seconds'], active['targets'])
                    atomic_json(out/'evaluation_progress.json', interim)
                    log(kind='evaluation_pool', label=label, completed_per_seat=128*len(rows), total_per_seat=pools*128,
                        balanced_win_percent=interim['balanced_win_percent'], balanced_ci95=interim['balanced_ci95'])
                result = evaluation_record(rows, baseline, coefficients, active['round'], label,
                                            active['training_seconds'], active['targets'])
                evaluations.append(result); atomic_json(folder/'result.json', result)
                active['evaluation_seconds'] += sum(r['seconds'] for r in rows)
            finally:
                search.clear(); del search, opponent; gc.collect(); torch.cuda.empty_cache()
                torch.set_rng_state(saved_cpu); torch.cuda.set_rng_state(saved_cuda)
            persist(); log(kind='evaluation_complete', result=result, elapsed_evaluation_seconds=time.perf_counter()-began)

        while active['training_seconds'] < config['training_minutes']*60 and elapsed() < (a.hours*60-24)*60:
            if (out/'PAUSE').exists(): persist(); log(kind='paused'); return
            if shutil.disk_usage(out).free < 10*2**30: persist(); log(kind='disk_guard'); return
            due = quick_due(active['training_seconds'], done_quick)
            if due is not None:
                assess(f'quick{due}', 1); done_quick.append(due); persist(); continue
            round_number = active['round']+1
            torch.manual_seed(a.seed+1009*round_number)
            began = time.perf_counter(); train_search.clear()
            log(kind='collection_start', collecting_round=round_number, episodes=episodes, updates=2048, strong_updates=6144)
            fresh, col = collect(train_search, episodes, 2048, log, strong_updates=6144, strong_phase=round_number%4)
            train_search.clear()
            teacher = deepen_targets(net, train_search, fresh, log, max_roots=32, updates=1024,
                                      budget_seconds=min(150., max(25., .25*col['seconds'])))
            replay = (replay+[fresh])[-8:]
            fitted = fit_weighted(net, opt, replay, steps=4000 if active['rejected_streak'] >= 2 else 3000,
                lr=3e-5*(.5 if active['rejected_streak'] >= 2 else 1), loss_kind='huber', log=log)
            active['round'] = round_number
            active['accepted_rounds'] += int(fitted['accepted'])
            active['rejected_streak'] = 0 if fitted['accepted'] else active['rejected_streak']+1
            active['training_seconds'] += time.perf_counter()-began; active['targets'] += col['targets']
            record = dict(round=round_number, training_seconds=active['training_seconds'],
                cumulative_targets=active['targets'], collection=col, teacher=teacher,
                fit=fitted, accepted_rounds=active['accepted_rounds'])
            history.append(record)
            # Every round keeps its OWN optimizer and replay as well as policy.
            state = dict(model=net.state_dict(), optimizer=opt.state_dict(), replay=replay,
                round=round_number, architecture='compact616_bounded', active=dict(active))
            save(out/f'round{round_number:04d}.pt', state)
            save(out/f'targets{round_number:04d}.pt', fresh)
            episodes = next_episodes(episodes, col['seconds'])
            persist(); log(kind='round_complete', **record, next_episodes=episodes)
        assess('final', 4)
        active['completed'] = True; persist()
        log(kind='completed_3h', note='Saved final policy, Adam and replay; VM left running. No automatic old-training resume.')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='artifacts/pbs55_refresh4_learning_20261107')
    p.add_argument('--parent', default='artifacts/pbs55_weighted_overnight_20261107')
    p.add_argument('--hours', type=float, default=3)
    p.add_argument('--seed', type=int, default=7110749)
    a = p.parse_args()
    try: main(a)
    except Exception:
        folder = Path(a.out); folder.mkdir(parents=True, exist_ok=True)
        atomic_json(folder/'status.json', dict(kind='failed', error=traceback.format_exc(),
            utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
        raise
