"""Extend saved opening comparisons, preserving and resuming the live learner.

No search/fitting settings change. Each score child resumes the same indexed
public seeds and saved opening; completed prefixes remain usable on failure.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT/'artifacts/pbs_sog_learning_lab_20261121'
OUT = LAB/'opening_idea_study_20261122'
RUN = LAB/'matrix_cycles_richer_20261122'
SEED = 2026112223
ARMS = {'projected64k': ('projected_payoff', 65536),
        'projected256k': ('projected_payoff', 262144),
        'projected4k': ('projected_payoff', 4096),
        'raw4k': ('raw_existing', 4096)}
PLAN = [(name, n) for n in (128, 256) for name in ARMS]
PLAN += [('projected64k', 512), ('projected256k', 512)]


def utc(): return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
def read(path): return json.loads(path.read_text())
def rows(path): return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
def atomic(path, value):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2)); tmp.replace(path)


def identity(pid):
    p = Path(f'/proc/{pid}')
    fields = (p/'stat').read_text().rsplit(')', 1)[1].split()
    return {'pid': pid, 'start': fields[19], 'state': fields[0],
            'command': (p/'cmdline').read_bytes().decode().split('\0')[:-1]}


def same(saved):
    try:
        live = identity(saved['pid'])
        return live['start'] == saved['start'] and live['command'] == saved['command'] and live['state'] != 'Z'
    except OSError:
        return False


def preflight(worker, adopt_paused=False):
    ident = identity(worker)
    assert any('run_pbs_sog_matrix_cycles.py' in s for s in ident['command'])
    assert RUN.name in ident['command'] and ident['state'] != 'Z'
    assert adopt_paused or ident['state'] not in ('T', 't')
    assert not (RUN/'STOP_AFTER_CYCLE').exists(), 'Another coordinator owns a boundary stop'
    assert read(OUT/'queue.json')['stage'] in ('complete', 'failed', 'superseded'), 'Another study is active'
    arms = {}
    for name, (source, extra) in ARMS.items():
        folder = OUT/name; config = read(folder/'config.json')
        assert config['source'] == f'matrix_fit_review_20261122/{source}.pt'
        assert config['extra_edges'] == extra and config['updates'] == 4096
        assert config['scorer'] == 'normalized_actual_D1'
        assert config['later_updates'] == 512 and config['later_extra_edges'] == 4096
        rr = rows(folder/'matches.jsonl')
        counts = {}
        for seat in (0, 1):
            ss = [r for r in rr if r['seat'] == seat]
            assert [r['index'] for r in ss] == list(range(len(ss)))
            assert all(r['seed'] == SEED and math.isfinite(r['controlled']) for r in ss)
            counts[str(seat)] = len(ss)
        arms[name] = dict(counts=counts, config=config,
            opening_sha256=hashlib.sha256((folder/'opening.pt').read_bytes()).hexdigest())
    return dict(worker=ident, arms=arms, plan=PLAN, utc=utc())


def summary():
    lines = ['# Opening precision extension', '', f'Updated {utc()}.', '',
        'Frozen policies, same saved openings and indexed public seed panel. '
        'Intervals measure sampling noise; each candidate faces its own D1.', '',
        '| Candidate | N P1 / P2 | P1 win, 95% CI | P2 win, 95% CI | Gap, 95% CI |',
        '|---|---:|---:|---:|---:|']
    data = {}; samples = {}
    for name in ARMS:
        r = read(OUT/name/'result.json'); data[name] = r
        samples[name] = rows(OUT/name/'matches.jsonl')
        scores = r['scores']; cells = []
        for seat in ('P1', 'P2'):
            s = scores[seat]; cells.append(f"{s['win_percent']:.3f}% [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]")
        lines.append(f"| {name} | {scores['P1']['n']} / {scores['P2']['n']} | " + ' | '.join(cells)
            + f" | {r['gap']:.3f}% [{r['gap_ci'][0]:.3f}, {r['gap_ci'][1]:.3f}] |")
    lines += ['', '## Matched public-seed differences', '',
        'Positive gap reduction favors the first candidate. Partial sample counts '
        'are explicit; use the final fixed-budget panel for conclusions.', '',
        '| Comparison | Common N P1 / P2 | Gap reduction, pp, 95% CI |', '|---|---:|---:|']
    paired = {}
    for ref, new in [('raw4k','projected4k'), ('projected4k','projected64k'),
                     ('projected64k','projected256k'), ('raw4k','projected64k')]:
        parts = []
        for seat in (0, 1):
            aa = {r['index']:r for r in samples[ref] if r['seat']==seat}
            bb = {r['index']:r for r in samples[new] if r['seat']==seat}
            ids = sorted(aa.keys() & bb.keys())
            diff = [100*(bb[i]['controlled']-aa[i]['controlled']) for i in ids]
            parts.append(dict(n=len(ids), gain=statistics.mean(diff), se=statistics.stdev(diff)/math.sqrt(len(diff))))
        gain = sum(p['gain'] for p in parts); half = 1.96*math.hypot(*(p['se'] for p in parts))
        label = f'{new} versus {ref}'
        paired[label] = dict(seats=parts, gap_reduction_pp=gain, ci95=[gain-half,gain+half])
        lines.append(f"| {label} | {parts[0]['n']} / {parts[1]['n']} | {gain:+.3f} [{gain-half:.3f}, {gain+half:.3f}] |")
    atomic(OUT/'precision_results.json', dict(utc=utc(), candidates=data, paired=paired))
    (OUT/'precision_results.md').write_text('\n'.join(lines)+'\n')


def watchdog(owner, worker, active, hours):
    deadline = time.monotonic()+hours*3600
    while same(owner) and time.monotonic()<deadline:
        time.sleep(5)
    # Only terminate the child process group recorded by this coordinator.
    receipt = read(OUT/'precision_queue.json')
    child = receipt.get('child')
    if child and not child['command']:
        # /proc/cmdline can briefly be empty across exec even after Popen.
        # The parent recorded the exact argument vector separately.
        child = dict(child, command=receipt['command'])
    if child and same(child):
        assert any('run_pbs_opening_idea_study.py' in s for s in child['command'])
        os.killpg(child['pid'], signal.SIGTERM)
        for _ in range(10):
            if not same(child): break
            time.sleep(1)
        if same(child): os.killpg(child['pid'], signal.SIGKILL)
    if same(owner): os.kill(owner['pid'], signal.SIGTERM)
    if same(worker): os.kill(worker['pid'], signal.SIGCONT)
    atomic(LAB/'dashboard_active.json', active)
    atomic(OUT/'precision_watchdog.json', dict(utc=utc(), stage='restored', reason='Coordinator exited or safety timeout'))


def main(a):
    import fcntl
    lock = (OUT/'precision.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    checked = preflight(a.worker, a.adopt_paused); worker = checked['worker']; owner = identity(os.getpid())
    original = read(LAB/'dashboard_active.json')
    restore = dict(original, phase='learning', last_study=OUT.name,
        study_description='Completed frozen-opening precision comparisons; original learning recipe restored.')
    atomic(OUT/'precision_preflight.json', checked)
    for name in ARMS:
        target = OUT/name/'result_initial64.json'
        if not target.exists(): atomic(target, read(OUT/name/'result.json'))
    paused = False; guard = None; child = None
    def log(**kw):
        value = dict(pid=os.getpid(), worker=a.worker, utc=utc(), **kw)
        atomic(OUT/'precision_queue.json', value); atomic(OUT/'queue.json', value)
        with (OUT/'precision_events.jsonl').open('a') as f: f.write(json.dumps(value)+'\n')
        print(json.dumps(value), flush=True)
    try:
        log(stage='starting', plan=PLAN)
        args = [sys.executable, __file__, '--watchdog', json.dumps(owner), json.dumps(worker), json.dumps(restore), '--hours', str(a.hours)]
        guard = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, start_new_session=True)
        os.kill(a.worker, signal.SIGSTOP); paused = True
        atomic(OUT/'precision_pause.json', dict(worker=worker, utc=utc(), status=read(RUN/'status.json')))
        atomic(LAB/'dashboard_active.json', dict(original, phase='studies', study=OUT.name, pause_kind='in_memory',
            study_description='Saved projected-opening precision: larger openings to512 trajectories per seat. Saved seeds and policies; learning resumes automatically.'))
        for number, (name, target) in enumerate(PLAN, 1):
            ss = rows(OUT/name/'matches.jsonl')
            if all(sum(r['seat']==seat for r in ss)>=target for seat in (0,1)): continue
            arm, extra = ARMS[name]
            command = [sys.executable, '-u', 'scripts/run_pbs_opening_idea_study.py', 'score',
                '--name', name, '--source', f'matrix_fit_review_20261122/{arm}.pt',
                '--extra', str(extra), '--updates', '4096', '--games', str(target), '--seed', str(SEED)]
            with (OUT/f'{name}_precision.log').open('a') as f:
                child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                    stdout=f, stderr=f, start_new_session=True)
                child_ident = identity(child.pid)
                child_ident['command'] = command
                log(stage='running', candidate=name, target_per_seat=target, job=number,
                    jobs=len(PLAN), child=child_ident, command=command)
                code = child.wait(timeout=2.5*3600)
            child = None
            if code: raise RuntimeError(f'{name} target{target} failed: exit{code}; saved score prefix retained')
            result = read(OUT/name/'result.json')
            assert all(result['scores'][seat]['n']>=target for seat in ('P1','P2'))
            assert hashlib.sha256((OUT/name/'opening.pt').read_bytes()).hexdigest()==checked['arms'][name]['opening_sha256']
            atomic(OUT/name/f'result_{target}_per_seat.json', result)
            summary()
            log(stage='block_complete', candidate=name, target_per_seat=target, job=number, jobs=len(PLAN))
        summary(); log(stage='complete', reason='Fixed sample budgets complete; original learner resumes')
    except Exception:
        log(stage='failed', error=traceback.format_exc()); raise
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try: child.wait(timeout=10)
            except subprocess.TimeoutExpired: os.killpg(child.pid, signal.SIGKILL); child.wait()
        if paused and same(worker):
            os.kill(a.worker, signal.SIGCONT)
            atomic(OUT/'precision_resume.json', dict(worker=worker, utc=utc()))
        atomic(LAB/'dashboard_active.json', restore)
        if guard is not None: guard.terminate()


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--worker', type=int, default=277538)
    p.add_argument('--hours', type=float, default=9.)
    p.add_argument('--launch', action='store_true'); p.add_argument('--preflight', action='store_true')
    p.add_argument('--replace-watchdog', action='store_true', help='Repair the guard without interrupting scoring')
    p.add_argument('--watchdog', nargs=3)
    p.add_argument('--projected-only', action='store_true')
    p.add_argument('--adopt-paused', action='store_true')
    a = p.parse_args()
    if a.projected_only: PLAN = [(name, n) for name, n in PLAN if name != 'raw4k']
    if a.replace_watchdog:
        receipt = read(OUT/'precision_queue.json'); owner = identity(receipt['pid'])
        worker = read(OUT/'precision_pause.json')['worker']
        assert same(owner) and same(worker)
        assert any('queue_pbs_opening_precision.py' in s for s in owner['command'])
        old_guards = []
        for entry in Path('/proc').iterdir():
            if not entry.name.isdigit(): continue
            try: candidate = identity(int(entry.name))
            except OSError: continue
            command = candidate['command']
            if '--watchdog' in command and any('queue_pbs_opening_precision.py' in s for s in command):
                guarded = json.loads(command[command.index('--watchdog')+1])
                if guarded['pid']==owner['pid']: old_guards.append(candidate)
        restore = dict(read(LAB/'dashboard_active.json'), phase='learning', last_study=OUT.name,
            study_description='Completed frozen-opening precision comparisons; original learning recipe restored.')
        guard = subprocess.Popen([sys.executable, __file__, '--watchdog', json.dumps(owner),
            json.dumps(worker), json.dumps(restore), '--hours', str(a.hours)],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        for candidate in old_guards:
            if same(candidate): os.kill(candidate['pid'], signal.SIGTERM)
        atomic(OUT/'precision_guard_repair.json', dict(utc=utc(), pid=guard.pid,
            replaced=[c['pid'] for c in old_guards], reason='Handle transient empty proc cmdline across child exec'))
        print(json.dumps(dict(watchdog=guard.pid, replaced=[c['pid'] for c in old_guards])))
    elif a.watchdog: watchdog(*(json.loads(v) for v in a.watchdog), a.hours)
    elif a.preflight: print(json.dumps(preflight(a.worker, a.adopt_paused), indent=2))
    elif a.launch:
        preflight(a.worker, a.adopt_paused)
        with (OUT/'precision_coordinator.log').open('a') as f:
            q = subprocess.Popen([sys.executable, '-u', __file__, '--worker', str(a.worker), '--hours', str(a.hours)]
                + (['--projected-only'] if a.projected_only else []) + (['--adopt-paused'] if a.adopt_paused else []),
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=f, stderr=f, start_new_session=True)
        atomic(OUT/'precision_launch.json', dict(pid=q.pid, utc=utc(), worker=a.worker, plan=PLAN))
        print(json.dumps(dict(pid=q.pid, plan=PLAN)))
    else: main(a)
