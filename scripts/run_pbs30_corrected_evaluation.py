"""Bounded, resumable evaluation of frozen overnight PBS30 checkpoints.

Fresh public trajectories are integrated over private hands. D1 construction
has its own fixed seed and persistent cache; scoring never exposes its seeds.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs30_runtime import game30, new_model
from scripts.pbs30_batched_eval import EvaluationSearch
from scripts.pbs30_response_service import make_attacker, model_fingerprint
from scripts.pbs30_range_eval import evaluate_ranges, fractional_summary
from scripts.run_pbs30 import atomic_json

REFERENCE = 'path:artifacts/cfr_plus_30_5090/cfr30_5090_lr1e4_fork_0210_20261006/1110m/average_policy'


def plan():
    return [dict(round=61, label='corrected_d1', opponent='d1', games=4096,
                 seconds=3600, particles=64, batch=256)] + [
        dict(round=r, label='corrected_historical', opponent=REFERENCE, games=8192,
             seconds=1200, particles=0, batch=1024) for r in (61, 1, 24)
    ] + [dict(round=24, label='corrected_d1', opponent='d1', games=2048,
              seconds=2700, particles=64, batch=256)]


def summarize_blocks(job, blocks):
    scores = [[], []]
    seconds = 0.
    seen = set()
    for block in blocks:
        key = (block['seat'], block['index'])
        if key in seen:
            raise ValueError('Duplicate completed evaluation block')
        seen.add(key)
        seat = block['seat']
        scores[seat].extend(block['result']['scores'][seat])
        seconds += block['result']['seconds']
    seats = [fractional_summary(s) for s in scores]
    gap = ci = None
    if all(seats):
        gap = 100-sum(s['win_percent'] for s in seats)
        if all(s['standard_error'] is not None for s in seats):
            radius = 196*math.sqrt(sum(s['standard_error']**2 for s in seats))
            ci = [gap-radius, gap+radius]
    return dict(round=job['round'], label=job['label'], opponent=job['opponent'],
                updates=512, particles=job['particles'], canonical_batch=64,
                seats=seats, gap_percent=gap, gap_ci95=ci, seconds=seconds,
                requested_games_per_seat=job['games'],
                complete=all(s and s['games'] >= job['games'] for s in seats),
                metric='fresh public trajectories; exact private-hand integration; approximate D1',
                numerical_protocol='deterministic canonical64, GPU belief updates',
                ci_scope='scoring randomness only; excludes attacker approximation')


@torch.no_grad()
def main(a):
    import fcntl
    out = Path(a.out)
    work = out/'corrected_eval'
    work.mkdir(parents=True, exist_ok=True)
    jobs = plan()
    queue = dict(kind='corrected_waiting_for_lock', jobs=jobs,
                 note='Frozen checkpoints only. Time caps apply per seat between completed blocks.')
    atomic_json(out/'precision_queue.json', queue)
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision('high')
        torch.manual_seed(1001)
        base = json.loads((out/'summary.json').read_text())
        context = {}
        def log(**kw):
            event = {**context, **kw, 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
            print(json.dumps(event), flush=True)
            with (out/'events.jsonl').open('a') as f:
                f.write(json.dumps(event)+'\n')
            atomic_json(out/'status.json', event)
        def publish(job, saved):
            record = summarize_blocks(job, saved['blocks'])
            training = next(t for t in base['training'] if t['round'] == job['round'])
            record['training_seconds'] = training['training_seconds']
            record['job_status'] = saved.get('status', 'running')
            base['evaluations'] = [e for e in base['evaluations']
                                   if (e['round'], e['label']) != (job['round'], job['label'])]
            base['evaluations'].append(record)
            atomic_json(out/'summary.json', base)
            atomic_json(work/f"{job['round']:04d}_{job['label']}_summary.json", record)
            return record

        for ji, job in enumerate(jobs):
            if (work/'PAUSE').exists():
                queue.update(kind='corrected_paused', current_job=ji)
                atomic_json(out/'precision_queue.json', queue)
                log(kind='corrected_evaluation_paused')
                return
            training = next(t for t in base['training'] if t['round'] == job['round'])
            context.update(round=job['round'], label=job['label'],
                           training_seconds=training['training_seconds'], targets=training['cumulative_targets'])
            statefile = work/f"{job['round']:04d}_{job['label']}_blocks.json"
            saved = json.loads(statefile.read_text()) if statefile.exists() else dict(blocks=[], spent=[0., 0.])
            if saved.get('status') in ('complete', 'time_cap'):
                publish(job, saved)
                continue
            queue.update(kind='corrected_running', current_job=ji)
            atomic_json(out/'precision_queue.json', queue)
            d, t, c = game30('cuda')
            net = new_model(d, t, c)
            net.chunk = 65536
            net.load_state_dict(torch.load(out/f"round{job['round']:04d}.pt", map_location='cuda', weights_only=False)['model'])
            search = EvaluationSearch(d, t, net, leaf_budget=262144, max_batch=2048, canonical_batch=64)
            identity = dict(model=model_fingerprint(search), updates=512, canonical_batch=64,
                            seed_base=11000411, construction_seed=91103, particles=job['particles'],
                            opponent=job['opponent'], batch=job['batch'])
            if 'identity' in saved and saved['identity'] != identity:
                raise ValueError('Saved scoring blocks belong to a different evaluation protocol')
            saved['identity'] = identity
            attacks = None
            if job['opponent'] == 'd1':
                # Reuse the validated round61 construction, but never its smoke
                # test scores. This queue uses independent scoring streams.
                cache = out.parent/'response_service_v7' if job['round'] == 61 else work/f"cache_r{job['round']:04d}"
                attacks = [make_attacker(search, s, 512, 64, seed=91103+s,
                                        path=cache/f'attacker_p64_seat{s}.sqlite', log=log) for s in (0, 1)]
            counts = [sum(len(b['result']['scores'][s]) for b in saved['blocks'] if b['seat'] == s) for s in (0, 1)]
            indices = [sum(b['seat'] == s for b in saved['blocks']) for s in (0, 1)]
            saved['status'] = 'running'
            atomic_json(statefile, saved)
            log(kind='corrected_evaluation_start', games_per_seat=job['games'], counts=counts,
                batch=job['batch'], particles=job['particles'], wall_cap_seconds=job['seconds'])
            try:
                while True:
                    progress = False
                    for seat in (0, 1):
                        if counts[seat] >= job['games'] or saved['spent'][seat] >= job['seconds']/2:
                            continue
                        if (work/'PAUSE').exists():
                            queue.update(kind='corrected_paused', current_job=ji)
                            atomic_json(out/'precision_queue.json', queue)
                            log(kind='corrected_evaluation_paused')
                            return
                        n = min(job['batch'], job['games']-counts[seat])
                        if job['opponent'] == 'd1' and counts[seat] == 0:
                            n = min(n, 64)  # early visible result, then larger batches
                        seed = 11000411 + 100000*job['round'] + 10000*seat + 97*indices[seat]
                        if job['opponent'] != 'd1':
                            seed += 40000000
                        started = time.perf_counter()
                        result = evaluate_ranges(search, 512, max(1, job['particles']), n, 3600, log,
                                                 seed=seed, batch=n, opponent=job['opponent'], seats=(seat,),
                                                 return_scores=True, attackers=attacks)
                        saved['spent'][seat] += time.perf_counter()-started
                        if not result['complete']:
                            atomic_json(statefile, saved)
                            raise RuntimeError('A scoring block exceeded its one-hour emergency cap; query cache retained')
                        saved['blocks'].append(dict(seat=seat, index=indices[seat], seed=seed, result=result))
                        counts[seat] += n
                        indices[seat] += 1
                        atomic_json(statefile, saved)
                        record = publish(job, saved)
                        log(kind='corrected_block_complete', counts=counts, seats=record['seats'],
                            gap_percent=record['gap_percent'], gap_ci95=record['gap_ci95'],
                            spent_seconds=saved['spent'])
                        progress = True
                    if not progress:
                        break
                saved['status'] = 'complete' if all(n >= job['games'] for n in counts) else 'time_cap'
                atomic_json(statefile, saved)
                record = publish(job, saved)
                log(kind='corrected_job_complete', **record)
            finally:
                if attacks:
                    for attack in attacks:
                        attack.population.store.close()
                    del attack
                del attacks, search, net
                torch.cuda.empty_cache()
        queue.update(kind='corrected_complete')
        atomic_json(out/'precision_queue.json', queue)
        log(kind='corrected_queue_complete')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='artifacts/pbs30_20261104/main')
    args = p.parse_args()
    try:
        main(args)
    except Exception:
        atomic_json(Path(args.out)/'status.json', dict(kind='corrected_evaluation_failed',
                    error=traceback.format_exc(), utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
        raise
