"""Build or benchmark continuation columns with a frozen neural suffix.

Default: four-claim rho/R leaves, P2 defender with Q/R early tables.
--defender-seat 0: three-claim mu/M leaves, P1 defender with M/hybrid early
tables. Values are always P1 payoffs. D1 replans at every responder turn;
fixed opponents use the supplied neural policy. Full counts build full columns,
while smaller counts sample stratified histories (or an explicit index window).
"""
from __future__ import annotations

import os
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import argparse
import ctypes
import hashlib
from itertools import combinations
import json
import math
import multiprocessing as mp
from pathlib import Path
import queue
import subprocess
import sys
import time
import traceback
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.build_cfr69_p2_p1_d1_column import (
    FirstReplyBPolicy, GPUFeatureFirstReplyBR, current_rss_bytes)
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout
from scripts.run_cfr69_nested_table_first import write_json
from liars_poker.infoset import CALL


def column_writer(args, pairs):
    from scripts.cfr69_four_storage import ColumnWriter
    return ColumnWriter(Path(args.output)/'column',pairs,69,126,
                        'responder' if args.opponent=='d1' else 'dense',args.store_source)


class TerminalAwareBR(GPUFeatureFirstReplyBR):
    def _fetch(self, hids):
        if getattr(self, 'terminal_shortcut', False):
            for hid in dict.fromkeys(map(int, hids)):
                if hid.bit_length() == self.k and hid not in self._probs:
                    row = np.zeros((self.n, self.k + 1), np.float32)
                    row[:, 0] = 1
                    self._probs.put(hid, row)
        super()._fetch(hids)

    def depth_one_choices_many(self, histories, hands, seat, history_batch_size=32):
        if not getattr(self, 'terminal_shortcut', False):
            return super().depth_one_choices_many(histories, hands, seat, history_batch_size)
        histories = np.asarray(histories, dtype=object)
        hands = np.asarray(hands)
        active = np.asarray([int(h).bit_length() < self.k for h in histories])
        result = np.full(len(hands), CALL, np.int16)
        if active.any():
            result[active] = super().depth_one_choices_many(histories[active], hands[active], seat, history_batch_size)
        return result


class UniformSecondBR(TerminalAwareBR):
    """Sensitivity control: defender's second action is uniform legal play."""
    def _fetch(self, hids):
        for hid in dict.fromkeys(map(int, hids)):
            if hid.bit_count() == 3 and hid not in self._probs:
                row = np.zeros((self.n, self.k + 1), np.float32)
                last = hid.bit_length() - 1
                row[:, 0] = 1 / (self.k - last)
                row[:, last + 2:] = 1 / (self.k - last)
                self._probs.put(hid, row)
        super()._fetch(hids)


def grouped(engine, history, hand):
    packed = np.packbits(history.to(torch.uint8).cpu().numpy(), axis=1, bitorder='little')
    hands = np.ascontiguousarray(hand.cpu().numpy(), dtype=np.int64)
    if not hasattr(engine, 'pilot_group'):
        fn = ctypes.CDLL(str(ROOT / 'artifacts/cfr69_d1_score_pilot.so')).cfr69_stable_groups
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                       ctypes.c_void_p, ctypes.c_void_p]
        fn.restype = ctypes.c_int
        engine.pilot_group = fn
    first = np.empty(len(hands), np.int32)
    inverse = np.empty(len(hands), np.int32)
    n = engine.pilot_group(packed.ctypes.data, hands.ctypes.data, len(hands),
                           first.ctypes.data, inverse.ctypes.data)
    return first[:n], inverse, packed


def cached_p2(engine, history, hand):
    first, inverse, packed = grouped(engine, history, torch.zeros_like(hand))
    hids = [int.from_bytes(packed[i].tobytes(), 'little') for i in first]
    engine.responder._fetch(hids)
    rows = np.stack([engine.responder._probs(hid) for hid in hids])
    probs = torch.as_tensor(rows, device=engine.device)
    return probs[torch.as_tensor(inverse.astype(np.int64), device=engine.device), hand]


def bounded_logits(engine, actor, hand, history):
    """Bound hidden-layer allocations when eight long early roots coincide."""
    output=torch.empty((len(hand),engine.n_claims+1),device=engine.device)
    for lo in range(0,len(hand),32768):
        hi=min(lo+32768,len(hand))
        features=torch.cat((engine.hand_features[hand[lo:hi]],history[lo:hi]),1)
        output[lo:hi]=engine.model[actor](features)
    return output


@torch.inference_mode()
def rollout(engine, root, h0, h1, uniforms, *, first_choices=None, first_probs=None,
            cached=False, dedup=False, compact=False, stats=None,
            shared_replicas=0, terminal_shortcut=False, verify_probs=False):
    """Integrate CALL exactly and sample continuing raises to termination."""
    device = engine.device
    n = len(h0)
    result = torch.zeros(n, device=device)
    ids = torch.arange(n, device=device)
    h0 = torch.as_tensor(h0.astype(np.int64), device=device)
    h1 = torch.as_tensor(h1.astype(np.int64), device=device)
    history = torch.zeros((n, engine.n_claims), device=device)
    history[:, root] = 1
    last = torch.full((n,), root[-1], device=device, dtype=torch.long)
    draw = torch.as_tensor(uniforms, device=device) if uniforms is not None else None
    mass = torch.ones(n, device=device)
    responder_seat=getattr(engine,'continuation_responder_seat',0)
    # Up to 69 raises are legal; the player at depth 69 must still CALL.
    for depth in range(len(root), 70):
        if not len(ids):
            break
        actor = depth & 1
        if terminal_shortcut:
            terminal = last == 68
            sign = torch.where(engine.truth[last[terminal], h0[terminal], h1[terminal]], 1., -1.)
            result[ids[terminal]] += mass[terminal] * (sign if actor else -sign)
            keep = ~terminal
            ids, h0, h1 = ids[keep], h0[keep], h1[keep]
            history, last, mass = history[keep], last[keep], mass[keep]
            if not len(ids):
                break
        hand = h1 if actor else h0
        is_br = actor == responder_seat and engine.responder is not None
        if is_br:
            if depth == len(root) and first_choices is not None:
                choices = torch.as_tensor(first_choices.astype(np.int64), device=device)[hand]
            else:
                choices = engine._response_actions(history, last, hand, depth - 1, seat=responder_seat)
            call = (choices == CALL).float()
        else:
            t = time.perf_counter()
            if first_probs is not None and depth == len(root):
                if shared_replicas:
                    raise ValueError('Fixed first rows do not support shared-replicas')
                probs=torch.as_tensor(first_probs,device=device)[hand]
            elif shared_replicas:
                first, inv, _ = grouped(engine, history, hand)
                selected = torch.as_tensor(first.astype(np.int64), device=device)
                inverse = torch.as_tensor(inv.astype(np.int64), device=device)
                if cached and actor != responder_seat and engine.responder is not None:
                    unique_probs = cached_p2(engine, history[selected], hand[selected])
                else:
                    logits = bounded_logits(engine,actor,hand[selected],history[selected])
                    logits[:, 1:].masked_fill_(engine.claim_indices[None] <= last[selected, None], -torch.inf)
                    unique_probs = torch.softmax(logits, dim=1)
                    if stats is not None:
                        stats['direct_network_rows'] += len(selected)
                # Each replicate samples a behavioral policy consistently across
                # hidden opposing hands. Marginal payoff estimators are unchanged;
                # correlation between different table entries is deliberately shared.
                u = torch.rand((len(selected), shared_replicas), device=device)
                cdf = unique_probs[:, 1:].cumsum(dim=1)
                group_choices = torch.searchsorted(cdf.contiguous(), (u * cdf[:, -1:]).contiguous(), right=True).clamp_max(68)
                if draw is not None and depth < draw.shape[1]:
                    draw[ids, depth] = u[inverse, ids % shared_replicas]
                call = unique_probs[:, 0][inverse]
            elif cached and actor != responder_seat and engine.responder is not None:
                probs = cached_p2(engine, history, hand)
            else:
                if dedup:
                    first, inv, _ = grouped(engine, history, hand)
                    selected = torch.as_tensor(first.astype(np.int64), device=device)
                    hh, hist, ll = hand[selected], history[selected], last[selected]
                else:
                    hh, hist, ll = hand, history, last
                logits = bounded_logits(engine,actor,hh,hist)
                legal = engine.claim_indices[None] > ll[:, None]
                probs = torch.softmax(logits.masked_fill(
                    ~torch.cat((torch.ones((len(ll), 1), device=device, dtype=torch.bool), legal), dim=1),
                    -torch.inf), dim=1)
                if stats is not None:
                    stats['direct_network_rows'] += len(hh)
                if dedup:
                    probs = probs[torch.as_tensor(inv.astype(np.int64), device=device)]
                    if verify_probs:
                        # Different GEMM batch shapes can perturb a CDF boundary.
                        # Check every probability on identical states before
                        # allowing rare trajectory divergence in the replay.
                        ref_logits=bounded_logits(engine,actor,hand,history)
                        ref_logits[:,1:].masked_fill_(engine.claim_indices[None]<=last[:,None],-torch.inf)
                        ref_probs=torch.softmax(ref_logits,dim=1)
                        torch.testing.assert_close(probs,ref_probs,atol=1e-5,rtol=1e-4)
            if stats is not None:
                stats['direct_policy_seconds'] += time.perf_counter() - t
            if not shared_replicas:
                call = probs[:, 0]
        sign = torch.where(engine.truth[last, h0, h1], 1., -1.)
        if actor == 0:
            sign = -sign
        result[ids] += mass * call * sign
        mass *= 1 - call
        keep = (mass >= 1e-12) & (last < 68)
        if not bool(keep.any()):
            break
        if is_br:
            nxt = choices[keep]
        elif shared_replicas:
            nxt = group_choices[inverse[keep], ids[keep] % shared_replicas]
        else:
            p = probs[keep, 1:]
            u = draw[ids[keep], depth] if draw is not None else torch.rand(int(keep.sum()), device=device)
            thresholds = u * p.sum(dim=1)
            nxt = (torch.cumsum(p, dim=1) <= thresholds[:, None]).sum(dim=1).clamp_max(68)
        ids, h0, h1 = ids[keep], h0[keep], h1[keep]
        history = history[keep]
        history.scatter_(1, nxt[:, None], 1)
        last, mass = nxt, mass[keep]
    if shared_replicas and uniforms is not None:
        uniforms[:] = draw.cpu().numpy()
    return result.cpu().numpy()


def setup(args):
    if getattr(args,'defender_seat',1)==0:
        if args.opponent=='d1':
            from scripts.cfr69_neural_suffix_policy import SuffixPolicy,responder
            policy=SuffixPolicy(args.blueprint,args.snapshot,prefix_mode='p1')
            br=responder(policy);br.max_batch_histories=args.fetch_batch
            policy.engine.responder_history_batch_size=args.responder_batch
            policy.engine.continuation_responder_seat=1
            return policy.engine,br
        path=getattr(args,'opponent_policy',None) or (args.blueprint if args.opponent=='b' else args.j_policy)
        engine=BatchedOpeningRollout(args.blueprint,'cuda',opponent=path)
        engine.continuation_responder_seat=1
        if getattr(args,'opponent_snapshot',None):
            from scripts.cfr69_r_policy import RPolicy
            engine.fixed_first_policy=RPolicy(Path(path),Path(args.opponent_snapshot),group_kernel='native')
        return engine,None
    if args.opponent == 'd1':
        if (Path(args.snapshot)/'p2_second_packed.npy').exists():
            from scripts.cfr69_r_policy import RPolicy, make_responder
            policy = RPolicy(Path(args.blueprint),Path(args.snapshot),group_kernel='native')
            responder = make_responder(policy)
            responder.max_batch_histories = args.fetch_batch
            policy.engine.responder_history_batch_size = args.responder_batch
            return policy.engine,responder
        policy = FirstReplyBPolicy(Path(args.blueprint), Path(args.snapshot), group_kernel='native')
        engine = policy.engine
        cls = UniformSecondBR if args.second_range == 'uniform' else TerminalAwareBR
        responder = cls(policy, depth=1, cache_size=32000,
                        max_batch_histories=args.fetch_batch)
        responder.choice_kernel = 'native'
        responder.terminal_shortcut = args.terminal_shortcut
        legal = [responder.rules.legal_actions_from_last(None)] + [
            responder.rules.legal_actions_from_last(i) for i in range(69)]
        responder._actions = lambda hid: legal[hid.bit_length()]
        engine.responder = responder
        engine.batch_responder = True
        engine.responder_history_batch_size = args.responder_batch
    else:
        path = getattr(args,'opponent_policy',None) or (args.blueprint if args.opponent == 'b' else args.j_policy)
        engine = BatchedOpeningRollout(path, 'cuda', opponent=args.blueprint)
        responder = None
    return engine, responder


def worker(args, wid, tasks, results):
    try:
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = args.precision == 'tf32'
        start = time.perf_counter()
        engine, br = setup(args)
        responder_seat=1-args.defender_seat
        pairs = np.load(Path(args.base_table) / 'hand_pairs.npy')
        writer = column_writer(args,pairs) if args.compact_output else None
        truth_cpu = engine.truth.cpu().numpy() if writer is not None else None
        panel = np.load(Path(args.output) / 'panel.npy')
        indices = np.load(Path(args.output) / 'indices.npy')
        values = None if args.no_values else np.load(Path(args.output) / 'values.npy', mmap_mode='r+')
        saved_actions = np.load(Path(args.output) / 'first_actions.npy', mmap_mode='r+')
        rng_buffer = np.empty((len(pairs) * args.reps, 69), np.float32)
        phases = dict(first_choice=0., draw=0., rollout=0., reduce_write=0., clear=0., store_write=0.)
        counters = dict(direct_network_rows=0, direct_policy_seconds=0.)
        init = time.perf_counter() - start
        total = 0
        records = []
        verify_max = 0.
        while True:
            batch = tasks.get()
            if batch is None:
                break
            t = time.perf_counter()
            roots = [tuple(map(int, panel[i])) for i in batch]
            block_values = []
            choices = None
            if br is not None and args.mode != 'reference':
                hids = [sum(1 << c for c in root) for root in roots]
                choices = br.depth_one_choices_many(
                    np.repeat(np.asarray(hids, dtype=object), len(engine.hands)),
                    np.tile(np.arange(len(engine.hands)), len(roots)), responder_seat,
                    history_batch_size=args.root_batch).reshape(len(roots), -1)
            phases['first_choice'] += time.perf_counter() - t
            for bi, at in enumerate(batch):
                root = roots[bi]
                troot = time.perf_counter()
                before = phases.copy()
                first = choices[bi] if choices is not None else None
                fixed_rows=(engine.fixed_first_policy.second_row(sum(1<<c for c in root))
                            if hasattr(engine,'fixed_first_policy') else None)
                if first is not None:
                    saved_actions[at] = first
                active = np.ones(len(pairs), dtype=bool)
                out = np.empty(len(pairs), np.float32)
                if first is not None:
                    active = first[pairs[:, responder_seat]] != CALL
                    truth = engine.truth[root[-1]].cpu().numpy()
                    out[~active] = np.where(truth[pairs[~active, 0], pairs[~active, 1]], -1., 1.)*(1 if responder_seat==0 else -1)
                h0 = np.repeat(pairs[active, 0], args.reps).astype(np.uint8)
                h1 = np.repeat(pairs[active, 1], args.reps).astype(np.uint8)
                t = time.perf_counter()
                uniforms = None
                if args.draw == 'cpu' or args.verify:
                    rng = np.random.default_rng(np.random.SeedSequence([args.seed, int(indices[at])]))
                    if args.verify:
                        all_draws = rng.random(rng_buffer.shape, dtype=np.float32, out=rng_buffer)
                        uniforms = all_draws[np.repeat(active, args.reps)]
                    else:
                        uniforms = rng.random((len(h0), 69), dtype=np.float32,
                                              out=rng_buffer[:len(h0)])
                else:
                    torch.manual_seed(args.seed + int(indices[at]))
                phases['draw'] += time.perf_counter() - t
                t = time.perf_counter()
                if len(h0):
                    payoff = rollout(engine, root, h0, h1, uniforms,
                                     first_choices=first, first_probs=fixed_rows, cached=args.mode == 'cached',
                                     dedup=args.dedup, stats=counters,
                                     shared_replicas=args.reps if args.shared_replicas else 0,
                                     terminal_shortcut=args.terminal_shortcut,
                                     verify_probs=args.verify)
                    out[active] = payoff.reshape(-1, args.reps).mean(axis=1)
                phases['rollout'] += time.perf_counter() - t
                if args.verify:
                    if args.shared_replicas:
                        all_draws[np.repeat(active, args.reps)] = uniforms
                    ref = rollout(engine, root, np.repeat(pairs[:, 0], args.reps).astype(np.uint8),
                                  np.repeat(pairs[:, 1], args.reps).astype(np.uint8), all_draws,
                                  first_choices=None, first_probs=fixed_rows, cached=False, dedup=False)
                    differences=np.abs(out-ref.reshape(-1,args.reps).mean(axis=1))
                    error = float(differences.max())
                    verify_max = max(verify_max, error)
                    rare_cdf_divergence=(br is None and args.dedup and
                        float(differences.mean())<1e-6 and float((differences>2e-4).mean())<1e-3)
                    if error > 2e-4 and not rare_cdf_divergence:
                        raise AssertionError(f'Four-claim optimization differs: {root}: {error}')
                    if error>2e-4:
                        print(json.dumps(dict(root=root,verification='probabilities_matched_rare_cdf_divergence',
                            max_error=error,mean_error=float(differences.mean()),
                            affected_fraction=float((differences>2e-4).mean()))),flush=True)
                t = time.perf_counter()
                if not np.isfinite(out).all() or np.max(np.abs(out)) > 1.00001:
                    raise AssertionError('Invalid payoff')
                if values is not None:
                    values[at] = out
                if writer is not None:
                    block_values.append(out.astype(np.float16))
                phases['reduce_write'] += time.perf_counter() - t
                records.append({'index': int(indices[at]), 'root': root,
                                'seconds': time.perf_counter() - troot,
                                'active_pair_fraction': float(active.mean()),
                                'phases': {k: phases[k] - before[k] for k in phases}})
                total += 1
            if writer is not None:
                t = time.perf_counter()
                latest = np.asarray(roots)[:,-1]
                call = np.where(truth_cpu[latest[:,None],pairs[:,0],pairs[:,1]],-1.,1.)
                writer.write(f'b_{int(indices[batch[0]])}',indices[batch],np.stack(block_values),
                             first_actions=choices,call_values=call)
                phases['store_write'] += time.perf_counter()-t
            t = time.perf_counter()
            if values is not None:
                values.flush()
            if args.resume_dense:
                saved_actions.flush()
                payload = np.asarray(values[batch]).tobytes() + np.asarray(saved_actions[batch]).tobytes()
                write_json(Path(args.output)/'done'/f'b_{batch[0]}.json',
                           dict(rows=batch,sha256=hashlib.sha256(payload).hexdigest()))
            if br is not None:
                br._probs.rows.clear()
                br._reach.cache_clear()
                br.opponent.cache.clear()
                engine.later_choices.clear()
            torch.cuda.empty_cache()
            phases['clear'] += time.perf_counter() - t
            results.put({'worker': wid, 'completed': len(batch)})
        summary = {'worker': wid, 'roots': total, 'initialization_seconds': init,
                   'wall_seconds': time.perf_counter() - start, 'phase_seconds': phases,
                   'counters': counters, 'rss_bytes': current_rss_bytes(),
                   'peak_rss_bytes': current_rss_bytes('VmHWM'),
                   'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(),
                   'verification_max_error': verify_max,
                   'responder_network_seconds': br.network_query_s if br else 0.,
                   'responder_network_rows': br.network_rows if br else 0,
                   'responder_score_seconds': getattr(br, 'choice_score_s', 0.),
                   'group_seconds': engine.later_group_s,
                   'pack_seconds': engine.later_pack_s}
        write_json(Path(args.output) / f'worker_{wid}.json', summary)
        with (Path(args.output) / f'roots_{wid}.jsonl').open('w') as f:
            for r in records:
                f.write(json.dumps(r) + '\n')
        results.put({'finished': wid})
    except BaseException:
        results.put({'error': traceback.format_exc(), 'worker': wid})
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--blueprint', default='artifacts/cfr69_opening_rollout_bench_20261020/base_policy')
    ap.add_argument('--defender-seat',type=int,choices=(0,1),default=1,
                    help='1: rho/R four-claim cut; 0: mu/M three-claim cut. Values always use P1 payoff.')
    ap.add_argument('--j-policy', default='artifacts/cfr69_opening_rollout_bench_20261020/j_policy')
    ap.add_argument('--snapshot', default='artifacts/cfr69_p2_nested_meta_20261023/solve_q09/snapshot_02000')
    ap.add_argument('--base-table', default='artifacts/cfr69_nested_meta_20261021/leaf_table_bj_16')
    ap.add_argument('--output', required=True)
    ap.add_argument('--count', type=int, default=256)
    ap.add_argument('--index-start',type=int,help='Consecutive production-history window for machine comparisons')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--root-batch', type=int, default=8)
    ap.add_argument('--fetch-batch', type=int, default=512)
    ap.add_argument('--responder-batch', type=int, default=32)
    ap.add_argument('--reps', type=int, default=16)
    ap.add_argument('--mode', choices=('reference', 'compact', 'cached'), default='cached')
    ap.add_argument('--draw', choices=('cpu', 'gpu'), default='cpu')
    ap.add_argument('--opponent', choices=('d1', 'b', 'j'), default='d1')
    ap.add_argument('--opponent-policy', help='Frozen opposing neural policy for a dense column; defender follows --blueprint')
    ap.add_argument('--opponent-snapshot',help='Mu fixed opponent: use exported R/S second-decision table at the three-claim boundary')
    ap.add_argument('--dedup', action='store_true')
    ap.add_argument('--verify', action='store_true')
    ap.add_argument('--early', action='store_true')
    ap.add_argument('--seed', type=int, default=20261024)
    ap.add_argument('--precision', choices=('fp32', 'tf32'), default='fp32')
    ap.add_argument('--second-range', choices=('b', 'uniform'), default='b')
    ap.add_argument('--shared-replicas', action='store_true')
    ap.add_argument('--terminal-shortcut', action='store_true')
    ap.add_argument('--no-values', action='store_true', help='Timing-only run; omit sampled value table')
    ap.add_argument('--compact-output', action='store_true', help='Write resumable compressed column blocks directly; no dense value file')
    ap.add_argument('--resume-dense', action='store_true', help='Preserve and verify completed dense blocks across restarts')
    args = ap.parse_args()
    if args.resume_dense and (args.compact_output or args.no_values):
        ap.error('--resume-dense requires dense values')
    if args.opponent_snapshot and (args.defender_seat!=0 or args.opponent=='d1' or args.shared_replicas):
        ap.error('--opponent-snapshot requires a fixed mu opponent without shared-replicas')
    depth=4 if args.defender_seat==1 else 3
    if args.defender_seat==0 and args.compact_output:
        ap.error('Mu outputs an M-compatible dense values.npy; omit --compact-output')
    if not 1<=args.count<=math.comb(69,depth):ap.error('Invalid history count')
    if args.opponent=='d1' and args.opponent_policy:
        ap.error('--opponent-policy is only for fixed neural opponents')
    if args.compact_output:
        if args.mode=='reference' and args.opponent=='d1':
            ap.error('Compact responder output requires precomputed first choices')
        args.no_values = True
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'metrics.json').exists():
        raise ValueError('Choose a fresh pilot directory')
    resume_existing = args.resume_dense and (out/'dense_identity.json').exists()
    if args.resume_dense:
        files = [Path(args.blueprint)/n for n in ('metadata.json','blobs.npz')]
        if args.opponent_policy:
            files += [Path(args.opponent_policy)/n for n in ('metadata.json','blobs.npz')]
        for folder in ([args.snapshot] if args.opponent=='d1' else []) + ([args.opponent_snapshot] if args.opponent_snapshot else []):
            files += [p for p in Path(folder).iterdir() if p.name in ('opening.npy','response.npy','p1_tables.pt.zst','p2_first.npy','p2_second_packed.npy')]
        identity = dict(settings={k:v for k,v in vars(args).items() if k not in ('output','workers')},
                        hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
        if resume_existing and json.loads((out/'dense_identity.json').read_text())!=identity:
            raise ValueError('Dense continuation identity changed')
        if not resume_existing and (out/'values.npy').exists():
            raise ValueError('Refusing to replace an existing dense file without a resume manifest')
    all_roots = np.asarray(list(combinations(range(69), depth)), dtype=np.uint8)
    rng = np.random.default_rng(args.seed)
    edges = np.linspace(0, len(all_roots), args.count + 1, dtype=int)
    idx = np.asarray([rng.integers(lo, hi) for lo, hi in zip(edges[:-1], edges[1:])])
    if args.early:
        idx = np.arange(args.count)
    if args.index_start is not None:
        if args.index_start<0 or args.index_start+args.count>len(all_roots):ap.error('Invalid history window')
        idx=np.arange(args.index_start,args.index_start+args.count)
    np.save(out / 'indices.npy', idx)
    np.save(out / 'panel.npy', all_roots[idx])
    pairs = np.load(Path(args.base_table) / 'hand_pairs.npy')
    writer = None
    if args.compact_output:
        files = [Path(args.blueprint)/name for name in ('metadata.json','blobs.npz')]
        if args.opponent=='j':
            files += [Path(args.j_policy)/name for name in ('metadata.json','blobs.npz')]
        if args.opponent_policy:
            files += [Path(args.opponent_policy)/name for name in ('metadata.json','blobs.npz')]
        if args.opponent=='d1':
            files += [Path(args.snapshot)/'p2_first.npy']
            if (Path(args.snapshot)/'p2_second_packed.npy').exists():
                files += [Path(args.snapshot)/'p2_second_packed.npy',Path(args.snapshot)/'complete.json']
        args.store_source = dict(opponent=args.opponent,seed=args.seed,reps=args.reps,
                                draw=args.draw,shared_replicas=args.shared_replicas,
                                precision=args.precision,second_range=args.second_range,
                                mode=args.mode,root_batch=args.root_batch,fetch_batch=args.fetch_batch,
                                hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
        if args.opponent_policy:args.store_source['opponent_policy']=args.opponent_policy
        writer = column_writer(args,pairs)
    if not args.no_values:
        values = np.lib.format.open_memmap(out / 'values.npy', mode='r+' if resume_existing else 'w+', dtype=np.float16,
                                          shape=(args.count, len(pairs)))
        if values.shape != (args.count,len(pairs)) or values.dtype != np.float16:raise ValueError('Dense shape mismatch')
        values.flush()
        del values
    existing_actions = (out/'first_actions.npy').exists()
    actions = np.lib.format.open_memmap(out / 'first_actions.npy', mode='r+' if existing_actions else 'w+', dtype=np.int16,
                                       shape=(args.count, 126))
    if not (args.compact_output or resume_existing) or not existing_actions: actions[:] = -2
    actions.flush()
    del actions
    if args.resume_dense:
        write_json(out/'dense_identity.json',identity)
        dense_check=np.load(out/'values.npy',mmap_mode='r')
        action_check=np.load(out/'first_actions.npy',mmap_mode='r')
    write_json(out / 'config.json', vars(args))
    ctx = mp.get_context('spawn')
    tasks, results = ctx.Queue(), ctx.Queue()
    reused = 0
    for lo in range(0, args.count, args.root_batch):
        batch = list(range(lo,min(lo+args.root_batch,args.count)))
        manifest = out/'column'/f'b_{int(idx[lo])}.json'
        dense_marker=out/'done'/f'b_{lo}.json'
        if args.resume_dense and dense_marker.exists():
            block=json.loads(dense_marker.read_text())
            digest=hashlib.sha256(np.asarray(dense_check[batch]).tobytes()+np.asarray(action_check[batch]).tobytes()).hexdigest()
            if block['rows']!=batch or block['sha256']!=digest:raise ValueError('Dense block verification failed')
            reused+=len(batch)
        elif args.compact_output and manifest.exists():
            block = json.loads(manifest.read_text())
            if block['public'] != idx[batch].tolist() or hashlib.sha256((manifest.parent/block['file']).read_bytes()).hexdigest()!=block['sha256']:
                raise ValueError('Saved continuation block is inconsistent')
            reused += len(batch)
        else:
            tasks.put(batch)
    for _ in range(args.workers):
        tasks.put(None)
    processes = []
    start = time.perf_counter()
    gpu_log = (out / 'gpu.csv').open('w')
    gpu = subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,utilization.gpu,memory.used',
                            '--format=csv,noheader,nounits', '-l', '1'], stdout=gpu_log)
    try:
        for wid in range(args.workers):
            p = ctx.Process(target=worker, args=(args, wid, tasks, results))
            p.start()
            processes.append(p)
        done, finished = reused, 0
        while finished < args.workers:
            try:
                r = results.get(timeout=10)
            except queue.Empty:
                if any(p.exitcode not in (None, 0) for p in processes):
                    raise RuntimeError('Worker exited unexpectedly')
                continue
            if 'error' in r:
                raise RuntimeError(r['error'])
            done += r.get('completed', 0)
            finished += int('finished' in r)
            write_json(out / 'progress.json', {'status': 'running', 'completed': done,
                                              'total': args.count, 'reused_roots':reused,
                                              'seconds': time.perf_counter() - start})
        for p in processes:
            p.join()
        wall = time.perf_counter() - start
        summaries = [json.loads(p.read_text()) for p in out.glob('worker_*.json')]
        records = [json.loads(line) for p in out.glob('roots_*.jsonl') for line in p.read_text().splitlines()]
        if writer is not None:
            writer.finish(allow_partial=args.count != math.comb(69,4))
        phases = {k: sum(s['phase_seconds'][k] for s in summaries) for k in summaries[0]['phase_seconds']}
        stats = {'wall_seconds': wall, 'roots_per_second': (args.count-reused) / wall,
                 'reused_roots':reused,
                 'full_column_hours': wall / (args.count-reused) * math.comb(69, depth) / 3600 if args.count>reused else None,
                 'phase_worker_seconds': phases,
                 'active_pair_fraction': float(np.mean([r['active_pair_fraction'] for r in records])) if records else None,
                 'responder_network_seconds': sum(s['responder_network_seconds'] for s in summaries),
                 'responder_score_seconds': sum(s['responder_score_seconds'] for s in summaries),
                 'responder_network_rows': sum(s['responder_network_rows'] for s in summaries),
                 'direct_network_rows': sum(s['counters']['direct_network_rows'] for s in summaries),
                 'direct_policy_seconds': sum(s['counters']['direct_policy_seconds'] for s in summaries),
                 'group_seconds': sum(s['group_seconds'] for s in summaries),
                 'peak_worker_rss_gb': max(s['peak_rss_bytes'] for s in summaries) / 1e9,
                 'verification_max_error': max(s['verification_max_error'] for s in summaries)}
        write_json(out / 'metrics.json', vars(args) | stats)
        write_json(out / 'progress.json', {'status': 'complete', 'completed': done, 'total': args.count})
        print(json.dumps(stats), flush=True)
    finally:
        # On failure, queued root tasks remain unread. Do not hang interpreter
        # shutdown waiting for the multiprocessing feeder to drain that queue.
        tasks.cancel_join_thread()
        results.cancel_join_thread()
        for p in processes:
            if p.is_alive():
                p.terminate()
            p.join(timeout=5)
        tasks.close()
        results.close()
        gpu.terminate()
        gpu.wait()
        gpu_log.close()


if __name__ == '__main__':
    main()
