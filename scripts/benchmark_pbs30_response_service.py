"""Frozen-target query accuracy, kernel tuning, cache and independent scoring."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import fcntl
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs30_runtime import game30, new_model, Engine
from scripts.pbs30_batched_eval import EvaluationSearch
from scripts.pbs30_evaluation import Population, D1
from scripts.pbs30_response_service import MeanEngine, IntegratedPopulation, IntegratedD1, make_attacker
from scripts.pbs30_range_eval import evaluate_ranges
from scripts.run_pbs30 import atomic_json


def legacy_q(attack, hid):
    pop = attack.population
    d, truth = attack.d, attack.truth
    reach = pop.states[hid][2].mean(0).numpy()
    mass = d*reach[None]
    mass /= np.maximum(mass.sum(1)[:, None], 1e-300)
    q = np.full((len(d), truth.shape[-1]+1), -np.inf)
    last = hid.bit_length()-1
    if last >= 0:
        q[:, 0] = (mass*(1-truth[:, :, last])).sum(1)
    for a in range(last+1, truth.shape[-1]):
        p = pop.probs[hid | (1 << a)]
        win = p[:, 0][None]*truth[:, :, a]+np.einsum('yb,hyb->hy', p[:, 1:], 1-truth)
        q[:, a+1] = (mass*win).sum(1)
    return q


@torch.no_grad()
def main(a):
    folder = Path(a.out)
    folder.mkdir(parents=True, exist_ok=True)
    state = dict(phase=a.phase, config=vars(a), results=[])
    def log(**kw):
        event = dict(kw, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        print(json.dumps(event), flush=True)
        atomic_json(folder/'status.json', event)
        with (folder/'events.jsonl').open('a') as f:
            f.write(json.dumps(event)+'\n')
    def record(**kw):
        state['results'].append(kw)
        atomic_json(folder/(a.phase+'_summary.json'), state)
        log(**kw)
    def sync():
        torch.cuda.synchronize()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(1001)
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        d, t, c = game30('cuda')
        net = new_model(d, t, c)
        net.chunk = 65536
        net.load_state_dict(torch.load(a.checkpoint, map_location='cuda', weights_only=False)['model'])
        search = EvaluationSearch(d, t, net, leaf_budget=a.leaf_budget, max_batch=2048, canonical_batch=a.canonical_batch)
        root = d.new_full((1, len(d)), 1/len(d))
        opening = search.solve(-1, 0, root, root, a.updates, values=False, trace=True)['trace'].cpu()
        weights = np.arange(1, a.updates+1)/(a.updates*(a.updates+1)/2)
        tree = search.tree(-1, 0)
        opening_pi = (opening[:, :30].double().numpy()*weights[:, None, None]).sum(0)
        mass = opening_pi@d.sum(1).cpu().numpy()
        # Most-common opening, and a later legal opening: same panel for all.
        claims = a.claims if a.claims else [int(np.argmax(mass)), 10]
        log(kind='start', phase=a.phase, claims=claims, opening_mass=mass.tolist())
        if a.phase == 'kernels':
            # Same realistic inherited states, all settings including high end.
            c0 = claims[0]
            r = max(c0+1, 8)
            edge0 = int((tree.column[:30] == c0+1).nonzero()[0])
            node = tree.masks.index(1 << c0)
            off, degree = int(tree.offsets[node]), int(tree.degrees[node])
            edge1 = off+int((tree.column[off:off+degree] == r+1).nonzero()[0])
            from scripts.pbs18_value_v2 import valid_range
            x = valid_range(opening[:, edge0].to('cuda')/35)
            y = valid_range(opening[:, edge1].to('cuda')/35)
            local = search.tree(r, 0)
            search.clear()
            for b in (16, 32, 64, 128, 256, 512, 1024):
                ids = torch.arange(b, device='cuda') % len(x)
                xx, yy = x[ids], y[ids]
                start = time.perf_counter()
                try:
                    engine = MeanEngine(local, net, b, 0, graph=True)
                except torch.cuda.OutOfMemoryError:
                    record(kind='batch_memory_limit', batch=b)
                    torch.cuda.empty_cache()
                    break
                sync()
                capture = time.perf_counter()-start
                engine.run(xx, yy, 4)
                sync()
                start = time.perf_counter()
                got = engine.run(xx, yy, a.updates)
                sync()
                elapsed = time.perf_counter()-start
                record(kind='kernel', method='integrated', batch=b, seconds=elapsed, rows_per_second=b/elapsed,
                       capture_seconds=capture, peak_gib=torch.cuda.max_memory_allocated()/2**30)
                if b in (32, 128):
                    expected_engine = Engine(local, net, b, False, True)
                    start = time.perf_counter()
                    result = expected_engine.run(xx, yy, a.updates)
                    sync()
                    elapsed = time.perf_counter()-start
                    # Reach average matches raw mean on supported root hands.
                    diff = (result['policy'][:, engine.ix]-got).abs()
                    supported = xx[:, None] > 0
                    error = float(torch.where(supported, diff, 0).max())
                    record(kind='kernel', method='legacy', batch=b, seconds=elapsed, rows_per_second=b/elapsed,
                           supported_mean_max_error=error)
                    del expected_engine
                del engine, got
                torch.cuda.empty_cache()
        elif a.phase == 'panel':
            histories = [1 << c for c in claims]
            versions = [('exact512', a.updates, True), ('legacy128', 128, False)]
            references = {}
            if a.reference:
                reference_dir = Path(a.reference)
                prior = json.loads((reference_dir/'panel_summary.json').read_text())
                for key in ('checkpoint', 'updates', 'canonical_batch', 'leaf_budget'):
                    assert prior['config'][key] == getattr(a, key), key
                with np.load(reference_dir/'exact512_q.npz', allow_pickle=False) as f:
                    references = {int(k): f[k].copy() for k in f.files}
                versions = []
            versions += [('conditional'+str(n), n, False) for n in a.budgets]
            for label, n, exact in versions:
                search.clear()
                if label.startswith('legacy'):
                    pop = Population(search, 0, a.updates, n, seed=91103, log=log)
                    attack = D1(pop)
                else:
                    pop = IntegratedPopulation(search, 0, a.updates, n, seed=91103, log=log, enumerate_opening=exact)
                    pop.opening = opening
                    attack = IntegratedD1(pop)
                start = time.perf_counter()
                attack.choices(histories)
                sync()
                elapsed = time.perf_counter()-start
                stats = []
                arrays = {}
                for hid in histories:
                    q = legacy_q(attack, hid) if label.startswith('legacy') else attack.q[hid]
                    arrays[str(hid)] = q
                    if exact:
                        references[hid] = q
                    ref = references[hid]
                    c0 = hid.bit_length()-1
                    reach = opening_pi[c0]
                    hand_mass = d.cpu().double().numpy()@reach
                    hand_mass /= hand_mass.sum()
                    legal = np.isfinite(ref)
                    error = np.where(legal, np.nan_to_num(q-ref, nan=0), 0)
                    chosen = q.argmax(1)
                    loss = ref.max(1)-ref[np.arange(35), chosen]
                    stats.append(dict(claim=c0, opening_mass=float(mass[c0]),
                                      weighted_rmse=float(np.sqrt((error**2*hand_mass[:, None]).sum()/legal[0].sum())),
                                      max_error=float(abs(error).max()),
                                      action_agreement=float((hand_mass*(chosen == ref.argmax(1))).sum()),
                                      reference_objective_loss=float(hand_mass@loss)))
                np.savez_compressed(folder/(label+'_q.npz'), **arrays)
                record(kind='panel_result', label=label, seconds=elapsed, stats=stats,
                       rows=pop.requested_particles, skipped=pop.skipped_particles,
                       unique_rows=getattr(getattr(pop, 'mean_search', None), 'unique_rows', None),
                       mean_seconds=getattr(getattr(pop, 'mean_search', None), 'seconds', None),
                       capture_seconds=getattr(getattr(pop, 'mean_search', None), 'capture_seconds', None))
                del attack, pop
                torch.cuda.empty_cache()
        elif a.phase == 'score':
            attacks = [make_attacker(search, s, a.updates, a.particles, seed=91103+s,
                                    path=folder/f'attacker_p{a.particles}_seat{s}.sqlite', log=log,
                                    calibrate=a.calibrate) for s in (0, 1)]
            # Fixed completed blocks: repeatable seed and persisted scores allow
            # interruption/restart without losing queries or pooling duplicates.
            scorefile = folder/f'scores_p{a.particles}.json'
            saved = json.loads(scorefile.read_text()) if scorefile.exists() else dict(blocks=[])
            for block in range(a.blocks):
                if any(r['block'] == block for r in saved['blocks']):
                    continue
                result = evaluate_ranges(search, a.updates, a.particles, a.games, 7200, log,
                                         seed=917317+7919*block, batch=a.games, attackers=attacks, return_scores=True)
                if not result['complete']:
                    raise RuntimeError('Incomplete scoring block; rerun resumes deterministic block and saved queries')
                result['block'] = block
                saved['blocks'].append(result)
                atomic_json(scorefile, saved)
                record(kind='score_block', result=result)
            for attack in attacks:
                attack.population.store.close()
            # Restart the attack objects to measure real disk-cache reuse,
            # replaying identical games purely as a timing/correctness check.
            attacks = [make_attacker(search, s, a.updates, a.particles, seed=91103+s,
                                    path=folder/f'attacker_p{a.particles}_seat{s}.sqlite', log=log,
                                    calibrate=a.calibrate) for s in (0, 1)]
            replay = evaluate_ranges(search, a.updates, a.particles, a.games, 7200, log,
                                     seed=917317, batch=a.games, attackers=attacks, return_scores=True)
            first = next(r for r in saved['blocks'] if r['block'] == 0)
            error = max(float(np.max(np.abs(np.asarray(replay['scores'][s])-first['scores'][s]))) for s in (0, 1))
            assert error < 1e-10
            record(kind='warm_replay', seconds=replay['seconds'], score_max_error=error,
                   newly_solved_mean_rows=sum(at.population.mean_search.rows for at in attacks),
                   note='Identical games used for timing only; not additional statistical samples')
            for attack in attacks:
                attack.population.store.close()
        state['complete'] = True
        atomic_json(folder/(a.phase+'_summary.json'), state)
        log(kind='complete', phase=a.phase)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=['kernels', 'panel', 'score'], required=True)
    p.add_argument('--out', default='artifacts/pbs30_20261104/response_service')
    p.add_argument('--checkpoint', default='artifacts/pbs30_20261104/main/round0061.pt')
    p.add_argument('--updates', type=int, default=512)
    p.add_argument('--leaf-budget', type=int, default=262144)
    p.add_argument('--canonical-batch', type=int, default=64)
    p.add_argument('--calibrate', action='store_true')
    p.add_argument('--reference', help='Reuse a completed matching exhaustive panel; benchmark conditional path only')
    p.add_argument('--claims', type=int, nargs='+')
    p.add_argument('--budgets', type=int, nargs='+', default=[16, 32, 64, 128])
    p.add_argument('--particles', type=int, default=64)
    p.add_argument('--games', type=int, default=32)
    p.add_argument('--blocks', type=int, default=4)
    main(p.parse_args())
