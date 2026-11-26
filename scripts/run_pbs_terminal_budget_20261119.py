"""Bounded compressed-terminal versus GSG planning diagnostic.

No campaign policy changes. Uses saved encountered beliefs, exact full-tail
best responses, and a common reference continuation for the GSG prefix check.
The wrapper preserves and resumes the live evaluator even on child failure.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, gc, json, signal, subprocess, sys, time, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_compact_hands import compact_game, gap_bound_percent
from scripts.pbs_call_depth import CallTree
from scripts.pbs_terminal_memory import solve_terminal_reference, terminal_certificate
from scripts.pbs_gsg_search import GSGSearch
from scripts.run_pbs_tail_oracle_study import scalar_score
from scripts.run_pbs30 import atomic_json

ROOT = Path('artifacts/pbs_own_d1_20261119')
OUT = ROOT/'terminal_budget'
REPORT = Path('docs/experiments/showdown_rank6/2026-11-19_04-00-00_own_d1_search_policy_campaign.md')


def event(**kw):
    value = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **kw)
    OUT.mkdir(parents=True, exist_ok=True); atomic_json(OUT/'status.json', value)
    with (OUT/'events.jsonl').open('a') as f: f.write(json.dumps(value)+'\n')
    print(json.dumps(value), flush=True)


def publish(rows):
    atomic_json(OUT/'results.json', rows)
    lines = [
        '## Bounded terminal-solving budget diagnostic', '',
        'Saved encountered N006 handoff PBSs, not a visitation-weighted panel. '
        'Each complete solve keeps all legal public actions and removes at most '
        '0.01% of modeled compatible-deal mass. Bounds concern this conditional '
        'game, not safety after a different opponent changes the true range.', '',
        '| Latest claim | Public ply | Kept hands | Updates | Total seconds | Conditional gap bound (pp) |',
        '|---|---:|---|---:|---:|---:|']
    for r in rows:
        for q in r.get('terminal', []):
            lines.append(f"| {r['last']+1} | {r['ply']} | {r['hands']} | {q['updates']} | {q['seconds']:.2f} | {q['full_gap_bound_pp']:.5f} |")
        if r.get('skipped'):
            lines.append(f"| {r['last']+1} | {r['ply']} | {r['hands']} | — | Memory envelope skip | — |")
    lines += ['', 'GSG timings include its three 32-update growth passes and final 512-update solve.', '',
              '| Latest claim | GSG seconds | Complete-solve gap bound at approximately GSG time | GSG first-two-ply gap with common reference continuation (pp) |',
              '|---|---:|---|---:|']
    for r in rows:
        if not r.get('gsg'): continue
        affordable = [q for q in r['terminal'] if q['seconds'] <= r['gsg']['seconds']]
        matched = f"{affordable[-1]['full_gap_bound_pp']:.5f} pp" if affordable else 'No measured complete solve fits'
        cell = f"{r['gsg_prefix']['full_gap_bound_pp']:.5f}" if r.get('gsg_prefix') else 'Pending'
        lines.append(f"| {r['last']+1} | {r['gsg']['seconds']:.2f} | {matched} | {cell} |")
    lines += ['',
        'The GSG prefix check substitutes its first two averaged decision layers '
        'into the final complete reference strategy; all later actions use the '
        'same reference. It isolates early planning quality. It is **not** the '
        'exploitability of deployed repeated GSG, and it uses averaged local '
        'policies rather than sampled-block deployment.', '',
        'Memory skips reflect the free capacity while the primary evaluator is '
        'paused in GPU memory, not the capacity of an otherwise empty 5090. '
        'Setup, solve and certification are included in terminal times. '
        'No terminal-switch rule is installed in the frozen evaluation.', '']
    text = REPORT.read_text(encoding='utf8')
    marker = '\n<!-- terminal-budget-live -->\n'
    if marker in text: text = text.split(marker)[0]
    REPORT.write_text(text+marker+'\n'.join(lines), encoding='utf8')


@torch.no_grad()
def run():
    d, t, c = setup(); positions = []; seen = set(); results = []
    for path in sorted(Path('artifacts/pbs_handoff_20261118/positions').glob('N006_*.pt')):
        for r in torch.load(path, map_location='cpu', weights_only=False):
            if (r['last'], r['history']) not in seen:
                positions.append(r); seen.add((r['last'], r['history']))
    assert positions, 'Saved encountered PBSs are missing'
    for last in (55, 47, 48):
        dest = OUT/f'claim_{last+1}.json'
        if dest.exists(): results.append(json.loads(dest.read_text())); continue
        r = next(q for q in positions if q['last'] == last)
        actor = int(r.get('actor', int(r['history']).bit_count()%2))
        x, y = (r[k].to(d.device) for k in ('x', 'y'))
        dd, tt, xx, yy, mapping = compact_game(d, t, x, y, 1e-4)
        torch.save(r, OUT/f'claim_{last+1}_input.pt')
        remaining = t.shape[-1]-last-1
        record = dict(last=last, actor=actor, history=r['history'], ply=int(r['history']).bit_count(),
                      remaining=remaining, hands=[len(mapping['p1']), len(mapping['p2'])],
                      omitted_mass=mapping['discarded_mass'], terminal=[])
        free, _ = torch.cuda.mem_get_info()
        estimate = ((1 << (remaining+1))-1)*len(dd)*4*11+2**30
        record.update(memory_envelope_gib=estimate/2**30, free_gib=free/2**30)
        if estimate > .85*free:
            record['skipped'] = 'Conservative memory envelope while primary evaluator remains resident'
            results.append(record); atomic_json(dest, record); publish(results); event(kind='memory_skip', **record); continue
        event(kind='gsg_start', last=last, hands=record['hands'])
        search = GSGSearch(d, t)
        began = time.perf_counter()
        engine, cx, cy, gm, metrics = search.prepare(last, actor, x, y)
        for key in ('p1', 'p2'): assert torch.equal(gm[key], mapping[key])
        engine.stream(cx, cy, 512, {}, lambda *args: None)
        p = engine.average(); tr = engine.tree
        prefix_edges = torch.cat([level['edges'] for level in tr.levels[:2]])
        prefix = dd.new_zeros(1, len(prefix_edges), len(dd))
        for seat in (0, 1):
            ix = torch.where(tr.actors[tr.parent[prefix_edges]] == seat)[0]
            edges = prefix_edges[ix]; nh = record['hands'][seat]
            prefix[:, ix, :nh] = p[seat][:, tr.local[edges]]
        prefix_parent = tr.parent[prefix_edges].cpu(); prefix_column = tr.column[prefix_edges].cpu()
        prefix = prefix.cpu(); torch.cuda.synchronize()
        record['gsg'] = dict(seconds=time.perf_counter()-began, edges=tr.e, final_updates=512)
        del p, engine, tr, search; gc.collect(); torch.cuda.empty_cache()
        event(kind='gsg_done', last=last, **record['gsg'])
        began_tree = time.perf_counter()
        tree = CallTree(dd, tt, last, actor, depth=remaining+2)
        torch.cuda.synchronize(); tree_seconds = time.perf_counter()-began_tree
        edges = torch.cat([level['edges'] for level in tree.levels[:2]])
        assert torch.equal(tree.parent[edges].cpu(), prefix_parent)
        assert torch.equal(tree.column[edges].cpu(), prefix_column)
        # Separate restarts permit memory-bounded exact certification at every
        # budget. These three budgets cost only 1.31x the longest solve.
        for updates in (128, 512, 2048):
            event(kind='terminal_start', last=last, updates=updates)
            torch.cuda.reset_peak_memory_stats(); began = time.perf_counter()
            policy, cert = solve_terminal_reference(tree, xx, yy, updates)
            torch.cuda.synchronize()
            item = dict(updates=updates, seconds=tree_seconds+time.perf_counter()-began,
                        peak_gib=torch.cuda.max_memory_allocated()/2**30, **scalar_score(cert))
            item['full_gap_bound_pp'] = float(gap_bound_percent(item['gap_percent'], mapping['discarded_mass']))
            record['terminal'].append(item)
            if updates == 2048:
                # Zero-chance padded hands retain a legal fallback distribution.
                for seat in (0, 1):
                    ix = torch.where(tree.actors[tree.parent[edges]] == seat)[0]
                    nh = record['hands'][seat]
                    policy[:, edges[ix], :nh] = prefix[:, ix, :nh].to(d.device)
                compared = scalar_score(terminal_certificate(tree, policy, xx, yy))
                compared['full_gap_bound_pp'] = float(gap_bound_percent(compared['gap_percent'], mapping['discarded_mass']))
                record['gsg_prefix'] = compared
            del policy, cert; gc.collect(); torch.cuda.empty_cache()
            atomic_json(dest, record); publish(results+[record]); event(kind='terminal_done', last=last, **item)
        results.append(record); atomic_json(dest, record); publish(results)
        del tree, dd, tt, xx, yy, prefix; gc.collect(); torch.cuda.empty_cache()
    event(kind='complete', cases=len(results))


def main(a):
    OUT.mkdir(parents=True, exist_ok=True)
    if a.child:
        try: run()
        except Exception: event(kind='failed', error=traceback.format_exc()); raise
        return
    pid = json.loads((ROOT/'worker_pid.json').read_text())['pid']
    assert b'run_pbs_general_d1.py' in Path(f'/proc/{pid}/cmdline').read_bytes()
    os.kill(pid, signal.SIGSTOP); began = time.time()
    atomic_json(OUT/'pause.json', dict(worker_pid=pid, paused=True))
    try:
        with (OUT/'worker.log').open('a') as f:
            result = subprocess.run([sys.executable, __file__, '--child'], stdout=f, stderr=subprocess.STDOUT, timeout=600)
        if result.returncode: raise RuntimeError('Terminal diagnostic failed; main evaluation still resumed')
    finally:
        os.kill(pid, signal.SIGCONT)
        atomic_json(OUT/'pause.json', dict(worker_pid=pid, paused=False, seconds=time.time()-began))
    print(json.dumps(dict(resumed=pid, seconds=time.time()-began)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--child', action='store_true'); main(p.parse_args())
