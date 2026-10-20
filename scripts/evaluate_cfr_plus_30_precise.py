#!/usr/bin/env python3
"""Stratified, belief-averaged depth-two BR scores for saved 30-claim policies.

Each shard scores the same own-hand sweeps and random inputs for every policy.
Each shard's two seats can run independently. Completed seat results and
combined shards survive evaluator restarts.
"""
from __future__ import annotations

import argparse
import fcntl
from fnmatch import fnmatchcase
import hashlib
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from liars_poker.algo.br_limited_dense import LimitedBestResponse
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.infoset import CALL
from liars_poker.serialization import load_policy


def atomic_json(path: Path, value: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_name(path.name + '.tmp')
    staged.write_text(json.dumps(value, indent=2, sort_keys=True), encoding='utf-8')
    os.replace(staged, path)


def targets(root: Path) -> list[dict]:
    found = []
    for arm in ('w512', 'w2048', 'sparse_uniform', 'sparse_guided'):
        for snap in sorted((root / arm / 'snapshots').glob('*')):
            policy = snap / 'average_policy'
            if (snap / 'READY.json').exists() and (policy / 'metadata.json').exists():
                found.append({'id': f'{arm}_{snap.name}_o4', 'arm': arm,
                              'snapshot': snap.name, 'kind': 'o4', 'policy': str(policy)})
    for policy in sorted((root / 'baseline_june').glob('*')):
        if (policy / 'metadata.json').exists():
            found.append({'id': f'june_{policy.name}_0060m',
                          'arm': f'june_{policy.name}', 'snapshot': '0060m',
                          'kind': 'june', 'policy': str(policy)})
    # Finish paired early snapshots before spending CPU on later ones.
    return sorted(found, key=lambda t: (int(t['snapshot'][:-1]),
                                        0 if t['arm'] == 'w512' else
                                        1 if t['arm'] == 'w2048' else 2,
                                        t['arm']))


@lru_cache(maxsize=2048)
def verified_incoming_marker(marker: Path, modified_ns: int) -> list[dict]:
    manifest = json.loads(marker.read_text(encoding='utf-8'))
    snapshot = marker.parent
    if manifest['source_run'] != snapshot.parent.parent.name or manifest['snapshot'] != snapshot.name:
        raise ValueError(f'Transfer marker does not match path: {marker}')
    found = []
    for kind, hashes in manifest['policies'].items():
        if kind != 'average_policy':
            continue
        policy = snapshot / kind
        for name, expected in hashes.items():
            path = policy / name
            if not path.is_file():
                raise FileNotFoundError(f'Incomplete policy transfer: {path}')
            result = hashlib.sha256()
            with path.open('rb') as source:
                for chunk in iter(lambda: source.read(4 * 1024 * 1024), b''):
                    result.update(chunk)
            digest = result.hexdigest()
            if digest != expected:
                raise ValueError(f'Policy transfer checksum mismatch: {path}')
        found.append({'id': f'{manifest["source_run"]}_{snapshot.name}_{kind}',
                      'arm': manifest['source_run'], 'snapshot': snapshot.name,
                      'kind': kind, 'policy': str(policy)})
    return found


def incoming_targets(root: Path) -> list[dict]:
    found = []
    for marker in sorted(root.glob('*/snapshots/*/TRANSFER_COMPLETE.json')):
        found.extend(verified_incoming_marker(marker, marker.stat().st_mtime_ns))
    return sorted(found, key=lambda target: int(target['snapshot'][:-1]), reverse=True)


def ordered_targets(found: list[dict], priority_arms: list[str]) -> list[dict]:
    remaining = sorted(found, key=lambda target: (-int(target['snapshot'][:-1]), target['id']))
    first = []
    for pattern in priority_arms:
        target = next((item for item in remaining if fnmatchcase(item['arm'], pattern)), None)
        if target is not None:
            first.append(target)
            remaining.remove(target)
    return first + remaining


def fallback_targets(root: Path) -> list[dict]:
    """Saved O4 policies from the earlier W2048 run, newest snapshot first."""
    found = []
    for snap in (root / 'w2048' / 'snapshots').glob('*'):
        policy = snap / 'average_policy'
        if (snap / 'READY.json').is_file() and (policy / 'metadata.json').is_file():
            found.append({'id': f'w2048_{snap.name}_o4', 'arm': 'w2048',
                          'snapshot': snap.name, 'kind': 'o4', 'policy': str(policy)})
    return sorted(found, key=lambda target: int(target['snapshot'][:-1]), reverse=True)


def is_cpu_fallback(target: dict, max_minute: int) -> bool:
    return (target.get('arm') == 'w2048' and
            int(target['snapshot'][:-1]) <= max_minute)


def terminal_expectation(solver: LimitedBestResponse, hid: int, hand: int,
                         seat: int, caller: int) -> float:
    """Expected win given every public action, including an opponent CALL."""
    mass = solver.blockers[hand] * solver._reach(hid, seat)
    if caller != seat:
        mass = mass * solver._probs(hid)[:, 0]
    total = float(mass.sum())
    if total <= 0:
        raise ArithmeticError('Sampled terminal history has zero belief mass')
    truth = solver.truth[solver._last_claim(hid)][hand]
    return float(np.dot(mass, truth if caller != seat else ~truth) / total)


def evaluate_seat(solver: LimitedBestResponse, seat: int, shard: int,
                  sweeps: int, progress_path: Path | None = None,
                  games_before: int = 0, total_seats: int = 2) -> np.ndarray:
    """One weighted sweep covers every responder hand type exactly once."""
    rng = np.random.default_rng(np.random.SeedSequence([30_2026, seat, shard]))
    own_prob = solver.hand_weights / solver.hand_weights.sum()
    conditional = solver.blockers / solver.blockers.sum(axis=1, keepdims=True)
    opp_cdf = np.cumsum(conditional, axis=1)
    # Generate inputs before playing, so divergent histories cannot shift the
    # random stream of later episodes. Shard IDs are shared across policies.
    opp_u = rng.random((sweeps, solver.n))
    action_u = rng.random((sweeps, solver.n, solver.k + 1))
    values = np.empty(sweeps, dtype=np.float64)
    started = time.monotonic()
    for sweep in range(sweeps):
        weighted = 0.0
        for hand in range(solver.n):
            opp = min(int(np.searchsorted(opp_cdf[hand], opp_u[sweep, hand],
                                          side='right')), solver.n - 1)
            hid = 0
            while True:
                turn = hid.bit_count() & 1
                if turn == seat:
                    action = solver._choice(hid, hand, seat)
                else:
                    legal = solver._actions(hid)
                    row = solver._probs(hid)[opp]
                    probs = np.asarray([row[0 if a == CALL else a + 1]
                                        for a in legal], dtype=np.float64)
                    probs /= probs.sum()
                    u = action_u[sweep, hand, hid.bit_count()]
                    col = min(int(np.searchsorted(np.cumsum(probs), u,
                                                  side='right')), len(legal) - 1)
                    action = legal[col]
                if action == CALL:
                    weighted += own_prob[hand] * terminal_expectation(
                        solver, hid, hand, seat, turn)
                    break
                hid |= 1 << action
        values[sweep] = weighted
        if progress_path is not None:
            completed_games = games_before + (sweep + 1) * solver.n
            total_games = total_seats * sweeps * solver.n
            elapsed = time.monotonic() - started
            remaining = (elapsed / (sweep + 1)) * (sweeps - sweep - 1)
            atomic_json(progress_path, {
                'shard': shard, 'seat': seat, 'sweeps_completed': sweep + 1,
                'sweeps_total': sweeps, 'hands_per_sweep': solver.n,
                'game_cases_completed': completed_games,
                'game_cases_total': total_games,
                'elapsed_s': elapsed, 'estimated_remaining_s': remaining,
                'updated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            })
    return values


def one(args: argparse.Namespace) -> None:
    import torch
    torch.set_num_threads(1)
    if args.output.exists():
        return
    started = time.perf_counter()
    policy, _spec = load_policy(str(args.policy))
    if args.device != 'cpu':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA was requested but is unavailable')
        policy.model_p1.to(args.device)
        policy.model_p2.to(args.device)
        policy.device = torch.device(args.device)
    solver = BatchedLimitedBestResponse(policy, depth=2, epsilon=1e-4,
                                        cache_size=args.cache_size)
    progress_path = args.output.with_suffix('.progress.json')
    if args.seat is None:
        seat0 = evaluate_seat(solver, 0, args.shard, args.sweeps, progress_path)
        seat1 = evaluate_seat(solver, 1, args.shard, args.sweeps, progress_path,
                              games_before=args.sweeps * solver.n)
        arrays = {'seat0': seat0, 'seat1': seat1}
    else:
        scores = evaluate_seat(solver, args.seat, args.shard, args.sweeps,
                               progress_path, total_seats=1)
        arrays = {f'seat{args.seat}': scores}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staged = args.output.with_name(args.output.name + '.tmp')
    try:
        with staged.open('wb') as out:
            np.savez_compressed(out, **arrays, n_hands=np.int64(solver.n),
                                sweeps=np.int64(args.sweeps), shard=np.int64(args.shard))
        os.replace(staged, args.output)
    finally:
        staged.unlink(missing_ok=True)
    atomic_json(progress_path, {'shard': args.shard, 'seat': args.seat,
                'sweeps_completed': args.sweeps, 'sweeps_total': args.sweeps,
                'hands_per_sweep': solver.n,
                'game_cases_completed': len(arrays) * args.sweeps * solver.n,
                'game_cases_total': len(arrays) * args.sweeps * solver.n,
                'complete': True,
                'updated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
    print(f'{args.policy} shard={args.shard} seat={args.seat} '
          f'games={solver.n*args.sweeps} elapsed={time.perf_counter()-started:.1f}s',
          flush=True)


def combine_seats(path: Path) -> bool:
    if path.exists():
        return True
    parts = [path.with_name(f'{path.stem}.seat{seat}.npz') for seat in (0, 1)]
    if not all(part.exists() for part in parts):
        return False
    with np.load(parts[0], allow_pickle=False) as first, \
         np.load(parts[1], allow_pickle=False) as second:
        if (int(first['shard']) != int(second['shard']) or
                int(first['n_hands']) != int(second['n_hands']) or
                int(first['sweeps']) != int(second['sweeps'])):
            raise ValueError(f'Seat results disagree for {path}')
        values = dict(seat0=first['seat0'], seat1=second['seat1'],
                      n_hands=first['n_hands'], sweeps=first['sweeps'],
                      shard=first['shard'])
    staged = path.with_name(path.name + '.tmp')
    with staged.open('wb') as out:
        np.savez_compressed(out, **values)
    os.replace(staged, path)
    return True


def stats(scores: np.ndarray) -> tuple[float, float]:
    mean = float(scores.mean())
    se = float(scores.std(ddof=1) / math.sqrt(len(scores))) if len(scores) > 1 else float('nan')
    return mean, se


def load_shards(root: Path, target_id: str, count: int | None) -> dict[int, tuple[np.ndarray, np.ndarray, int]]:
    rows = {}
    shard_dir = root / 'shards' / target_id
    paths = (shard_dir / f'{shard:03d}.npz' for shard in range(count)) if count is not None else (
        path for path in shard_dir.glob('*.npz') if path.stem.isdigit())
    for path in paths:
        if not path.exists():
            continue
        shard = int(path.stem)
        with np.load(path, allow_pickle=False) as arr:
            rows[shard] = (arr['seat0'].astype(np.float64),
                           arr['seat1'].astype(np.float64), int(arr['n_hands']))
    return rows


def extra_target(target: dict, args: argparse.Namespace) -> bool:
    return (args.extra_shards != 0 and
            (any(fnmatchcase(target['arm'], pattern) for pattern in args.extra_arm) or
             target['id'] == args.extra_control_id))


def report(root: Path, found: list[dict], shards: int, extra_shards: int = 0,
           extra_arms: tuple[str, ...] = (), extra_control_id: str = '') -> None:
    counts = {target['id']: (None if extra_shards == -1 else shards + extra_shards)
              if extra_shards and (any(fnmatchcase(target['arm'], pattern) for pattern in extra_arms)
                                   or target['id'] == extra_control_id)
              else shards for target in found}
    data = {target['id']: load_shards(root, target['id'], counts[target['id']])
            for target in found}
    summaries = []
    for t in found:
        rows = data[t['id']]
        if not rows:
            continue
        a = np.concatenate([rows[k][0] for k in sorted(rows)])
        b = np.concatenate([rows[k][1] for k in sorted(rows)])
        # Independent RNG streams for the two seats; pair only across policies.
        p0, se0 = stats(a)
        p1, se1 = stats(b)
        se = math.hypot(se0, se1)
        estimate = p0 + p1 - 1
        summaries.append({**{k: t[k] for k in ('id', 'arm', 'snapshot', 'kind', 'policy')},
                          'depth': 2, 'evaluation_mode': 'stratified_terminal_belief',
                          'p_first': p0, 'p_second': p1,
                          'discovered_exploitability': estimate,
                          'standard_error': se, 'half_width_95': 1.96 * se,
                          'lower_confidence_bound': max(0.0, estimate - 1.96 * se),
                          'games_per_seat': len(a) * next(iter(rows.values()))[2],
                          'completed_shards': len(rows),
                          'target_shards': shards if counts[t['id']] is None else counts[t['id']],
                          'extra_unbounded': counts[t['id']] is None,
                          'base_target_shards': shards,
                          'sweeps': len(a)})
    comparisons = []
    t_by_id = {t['id']: t for t in found}
    pairs = []
    for t in found:
        if t['arm'] == 'sparse_guided':
            other = f'sparse_uniform_{t["snapshot"]}_o4'
            if other in t_by_id:
                pairs.append((t['id'], other))
        if t['arm'] == 'w512':
            other = f'w2048_{t["snapshot"]}_o4'
            if other in t_by_id:
                pairs.append((t['id'], other))
        if t['arm'] in ('w512', 'w2048') and t['kind'] == 'o4':
            minute = int(t['snapshot'][:-1])
            prev = f'{t["arm"]}_{minute-60:04d}m_o4'
            if prev in t_by_id:
                pairs.append((t['id'], prev))
            if minute == 60:
                pairs.extend((t['id'], baseline['id']) for baseline in found
                             if baseline['kind'] == 'june')
    for left, right in pairs:
        a, b = data[left], data[right]
        common = sorted(a.keys() & b.keys())
        if not common:
            continue
        differences = []
        n_hands = a[common[0]][2]
        for shard in common:
            if a[shard][2] != b[shard][2] or len(a[shard][0]) != len(b[shard][0]):
                raise ValueError(f'Pairing mismatch: {left} vs {right}, shard {shard}')
            differences.append((a[shard][0] - b[shard][0]) +
                               (a[shard][1] - b[shard][1]))
        delta = np.concatenate(differences)
        mean, se = stats(delta)
        comparisons.append({'left': left, 'right': right,
                            'difference_left_minus_right': mean,
                            'standard_error': se, 'half_width_95': 1.96 * se,
                            'ci95': [mean - 1.96 * se, mean + 1.96 * se],
                            'paired_sweeps': len(delta),
                            'paired_games_per_seat': len(delta) * n_hands})
    atomic_json(root / 'summary.json', summaries)
    atomic_json(root / 'paired.json', comparisons)


def queue(args: argparse.Namespace) -> None:
    root = args.output_root.resolve()
    out = root / 'precise_evaluations'
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'queue.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        active = {}
        while True:
            paused = (root / 'PAUSE_EVAL').exists()
            if args.incoming_root:
                found = incoming_targets(args.incoming_root)
                if args.fallback_root:
                    found.extend(fallback_targets(args.fallback_root))
            else:
                found = targets(root)
            found = ordered_targets(found, args.priority_arm)
            for proc, (target_id, shard, seat, started, device, handle) in list(active.items()):
                code = proc.poll()
                if code is None and time.monotonic() - started <= args.timeout_s:
                    continue
                if code is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    code = -1
                handle.close()
                if code != 0:
                    atomic_json(out / 'failures' / target_id / f'{shard:03d}.seat{seat}.json',
                                {'target': target_id, 'shard': shard, 'seat': seat,
                                 'exit_code': code, 'device': device})
                    print(f'[failure] {target_id} shard={shard} seat={seat} exit={code}',
                          flush=True)
                del active[proc]
            running = {(target_id, shard, seat)
                       for target_id, shard, seat, _, _, _ in active.values()}
            pending = {'cuda': [], 'cpu': []}
            for target in found:
                device = ('cpu' if args.cpu_workers > 0 and args.fallback_root and
                          is_cpu_fallback(target, args.cpu_fallback_max_minute)
                          else args.device)
                for shard in range(args.shards):
                    dst = out / 'shards' / target['id'] / f'{shard:03d}.npz'
                    if combine_seats(dst):
                        continue
                    for seat in (0, 1):
                        part = dst.with_name(f'{dst.stem}.seat{seat}.npz')
                        failure = out / 'failures' / target['id'] / f'{shard:03d}.seat{seat}.json'
                        if part.exists() or (target['id'], shard, seat) in running:
                            continue
                        failed_device = json.loads(failure.read_text()).get('device') if failure.exists() else None
                        if not failure.exists():
                            pending[device].append((target, shard, seat))
                        elif failed_device == 'cuda' and args.cpu_workers:
                            pending['cpu'].append((target, shard, seat))
            worker_limits = {'cuda': args.workers,
                             'cpu': args.cpu_workers if args.device == 'cuda' else args.workers}
            baseline_gpu_busy = bool(pending['cuda']) or any(
                item[4] == 'cuda' and item[1] < args.shards for item in active.values()
            )
            if not paused and not (root / 'ALL_DONE').exists() and not baseline_gpu_busy and args.extra_shards:
                eligible = [target for target in found if extra_target(target, args)]
                def extra_progress(target):
                    shard_dir = out / 'shards' / target['id']
                    completed = sum(path.stem.isdigit() and int(path.stem) >= args.shards
                                    for path in shard_dir.glob('*.npz'))
                    return completed, -int(target['snapshot'][:-1]), target['id']

                for target in sorted(eligible, key=extra_progress):
                    completed, _, _ = extra_progress(target)
                    if args.extra_shards > 0 and completed >= args.extra_shards:
                        continue
                    block_start = args.shards + (completed // args.extra_round_shards) * args.extra_round_shards
                    block_end = block_start + args.extra_round_shards
                    if args.extra_shards > 0:
                        block_end = min(block_end, args.shards + args.extra_shards)
                    shard_dir = out / 'shards' / target['id']
                    for shard in range(block_start, block_end):
                        dst = shard_dir / f'{shard:03d}.npz'
                        if combine_seats(dst):
                            continue
                        for seat in (0, 1):
                            part = dst.with_name(f'{dst.stem}.seat{seat}.npz')
                            failure = out / 'failures' / target['id'] / f'{shard:03d}.seat{seat}.json'
                            if part.exists() or (target['id'], shard, seat) in running:
                                continue
                            failed_device = json.loads(failure.read_text()).get('device') if failure.exists() else None
                            if not failure.exists():
                                pending['cuda'].append((target, shard, seat))
                            elif failed_device == 'cuda' and args.cpu_workers:
                                pending['cpu'].append((target, shard, seat))
                    break
            for device in ('cuda', 'cpu'):
                while pending[device] and not paused and sum(
                        1 for item in active.values() if item[4] == device
                ) < worker_limits[device]:
                    available = worker_limits[device] - sum(
                        1 for item in active.values() if item[4] == device
                    )
                    first_target, first_shard, _ = pending[device][0]
                    if (device == 'cuda' and first_shard >= args.shards and
                            len(pending[device]) > 1 and
                            pending[device][1][0]['id'] == first_target['id'] and
                            pending[device][1][1] == first_shard and available < 2):
                        break
                    available_kib = next(
                        int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()
                        if line.startswith('MemAvailable:')
                    )
                    if available_kib < 15 * 1024**2:
                        break
                    target, shard, seat = pending[device].pop(0)
                    dst = out / 'shards' / target['id'] / f'{shard:03d}.seat{seat}.npz'
                    log = out / 'logs' / target['id'] / f'{shard:03d}.seat{seat}.log'
                    log.parent.mkdir(parents=True, exist_ok=True)
                    handle = log.open('a', encoding='utf-8')
                    cmd = [sys.executable, '-u', str(Path(__file__).resolve()), 'one',
                           '--policy', target['policy'], '--output', str(dst),
                           '--shard', str(shard), '--seat', str(seat),
                           '--sweeps', str(args.sweeps), '--device', device,
                           '--cache-size', str(args.cache_size)]
                    env = dict(os.environ, OMP_NUM_THREADS='1',
                               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                               NUMEXPR_NUM_THREADS='1')
                    if device == 'cpu':
                        env['CUDA_VISIBLE_DEVICES'] = ''
                    proc = subprocess.Popen(cmd, cwd=REPO, env=env,
                                            stdout=handle, stderr=subprocess.STDOUT)
                    active[proc] = (target['id'], shard, seat, time.monotonic(), device, handle)
                    running.add((target['id'], shard, seat))
            report(out, found, args.shards, args.extra_shards,
                   tuple(args.extra_arm), args.extra_control_id)
            active_cuda = sum(1 for item in active.values() if item[4] == 'cuda')
            active_cpu = sum(1 for item in active.values() if item[4] == 'cpu')
            pending_count = sum(len(items) for items in pending.values())
            print(f'[queue] policies={len(found)} active={len(active)} '
                  f'gpu_active={active_cuda} cpu_active={active_cpu} '
                  f'pending={pending_count} paused={paused}', flush=True)
            if paused and not active:
                return
            if (root / 'ALL_DONE').exists() and not active and not pending_count:
                return
            time.sleep(15)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('one', 'queue', 'report'))
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--incoming-root', type=Path)
    parser.add_argument('--fallback-root', type=Path,
                        help='append saved earlier W2048 O4 snapshots, latest first')
    parser.add_argument('--cpu-workers', type=int, default=0,
                        help='CPU-only workers for older W2048 fallback policies')
    parser.add_argument('--cpu-fallback-max-minute', type=int, default=720,
                        help='send W2048 fallback snapshots at or below this minute to CPU')
    parser.add_argument('--policy', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--sweeps', type=int, default=58)
    parser.add_argument('--shards', type=int, default=30)
    parser.add_argument('--extra-shards', type=int, default=0,
                        help='extra shards per selected policy; -1 continues without a cap')
    parser.add_argument('--extra-round-shards', type=int, default=10)
    parser.add_argument('--priority-arm', action='append', default=[],
                        help='arm name or glob; repeat in priority order, newest snapshot first')
    parser.add_argument('--extra-arm', action='append', default=[],
                        help='arm name or glob for idle-time top-ups; may be repeated')
    parser.add_argument('--extra-control-id', default='')
    parser.add_argument('--workers', type=int, default=24)
    parser.add_argument('--timeout-s', type=int, default=1800)
    parser.add_argument('--seat', type=int, choices=(0, 1))
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--cache-size', type=int, default=100_000)
    args = parser.parse_args()
    if args.extra_shards < -1 or args.extra_round_shards < 1:
        parser.error('extra-shards must be -1 or nonnegative; extra-round-shards must be positive')
    if args.command == 'queue' and args.extra_shards and (args.device != 'cuda' or not args.extra_arm):
        parser.error('extra shards require --device cuda and --extra-arm')
    if args.command == 'one':
        if args.policy is None or args.output is None:
            parser.error('one requires --policy and --output')
        one(args)
    else:
        if args.output_root is None:
            parser.error(f'{args.command} requires --output-root')
        if args.command == 'queue':
            queue(args)
        else:
            found = incoming_targets(args.incoming_root) if args.incoming_root else targets(args.output_root.resolve())
            if args.fallback_root:
                found.extend(fallback_targets(args.fallback_root))
            found = ordered_targets(found, args.priority_arm)
            report(args.output_root.resolve() / 'precise_evaluations', found,
                   args.shards, args.extra_shards, tuple(args.extra_arm), args.extra_control_id)


if __name__ == '__main__':
    main()
