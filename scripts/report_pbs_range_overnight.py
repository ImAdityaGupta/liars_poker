"""Mirror small live score summaries into the overnight experiment report.

Read-only HTTP client: no experiment control, model downloads, or credentials.
Run detached on the laptop while its existing dashboard tunnel is available.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'artifacts/pbs_range_overnight_live_20261123'
REPORT = ROOT/'docs/experiments/showdown_rank6/2026-11-23_05-45-00_range_conditioned_continuation.md'
BEGIN = '<!-- overnight-score-panel:start -->'
END = '<!-- overnight-score-panel:end -->'
ORDER = ['projected4k', 'projected64k', 'projected256k', 'nov10_exact', 'range_backward1_4k']
LABELS = {
    'projected4k': 'Projected learned M / 4k opening',
    'projected64k': 'Projected learned M / 64k opening',
    'projected256k': 'Projected learned M / 256k opening',
    'nov10_exact': 'Frozen November 10 M / 4k opening',
    'range_backward1_4k': 'Independent range-conditioned M / 4k opening',
}


def atomic(path, text):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(text, encoding='utf-8')
    tmp.replace(path)


def score(value):
    if not value:
        return 'Pending'
    ci = value.get('ci95')
    interval = f' [{ci[0]:.3f}, {ci[1]:.3f}]' if ci else ' [CI pending]'
    return f"{value['win_percent']:.3f}%{interval}"


def update(payload):
    now = datetime.now(timezone.utc).isoformat(timespec='seconds')
    study = payload.get('study', {})
    found = {r['name']: r for r in study.get('results', [])}
    status = study.get('status', {}) if study.get('active') else payload.get('status', {})
    lines = [BEGIN, '## Live overnight precision panel', '', f'Last copied to laptop: **{now}**.', '',
             'These are controlled own-D1 scores. Intervals describe trajectory sampling noise; '
             'they do not certify exact exploitability. Partial panels are provisional.', '',
             '| Candidate | N P1 / P2 | P1 win, 95% CI | P2 win, 95% CI | Gap, pp, 95% CI | Panel |',
             '|---|---:|---:|---:|---:|---|']
    for name in ORDER:
        r = found.get(name)
        if not r:
            continue
        a, b = (r['scores'].get(s) for s in ('P1', 'P2'))
        n = f"{a['n'] if a else 0} / {b['n'] if b else 0}"
        ci = r.get('gap_ci')
        gap = 'Pending' if r.get('gap') is None else f"{r['gap']:.3f}"
        if ci:
            gap += f' [{ci[0]:.3f}, {ci[1]:.3f}]'
        state = 'Provisional' if r.get('provisional') else 'Complete'
        if r.get('running'):
            state += f"; target {r.get('target_per_seat', '?')}/seat"
        lines.append(f'| {LABELS[name]} | {n} | {score(a)} | {score(b)} | {gap} | {state} |')
    lines += ['', f"Worker stage at last fetch: `{status.get('stage', 'unknown')}` "
              f"(event {status.get('utc', 'unknown')}).", '', END]
    text = REPORT.read_text(encoding='utf-8')
    if BEGIN in text and END in text:
        before, rest = text.split(BEGIN, 1)
        _, after = rest.split(END, 1)
        text = before+'\n'.join(lines)+after
    else:
        text = text.rstrip()+'\n\n'+'\n'.join(lines)+'\n'
    atomic(REPORT, text)
    atomic(OUT/'dashboard_state.json', json.dumps(payload, indent=2))
    atomic(OUT/'last_fetch.json', json.dumps(dict(utc=now, stage=status.get('stage')), indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--hours', type=float, default=24)
    p.add_argument('--interval', type=float, default=120)
    p.add_argument('--once', action='store_true')
    p.add_argument('--launch', action='store_true')
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.launch:
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        command = [sys.executable, str(Path(__file__).resolve()), '--hours', str(a.hours), '--interval', str(a.interval)]
        with (OUT/'mirror_stdout.log').open('a') as out, (OUT/'mirror_stderr.log').open('a') as err:
            child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                     creationflags=flags, start_new_session=os.name != 'nt')
        atomic(OUT/'mirror_process.json', json.dumps(dict(pid=child.pid, command=command), indent=2))
        print(child.pid)
        return
    until = time.monotonic()+a.hours*3600
    while True:
        try:
            with urlopen('http://localhost:18813/api/state', timeout=20) as response:
                update(json.load(response))
        except Exception as error:
            with (OUT/'errors.log').open('a', encoding='utf-8') as f:
                f.write(f'{datetime.now(timezone.utc).isoformat()} {error!r}\n')
            if a.once:
                raise
        if a.once or time.monotonic()+a.interval > until:
            return
        time.sleep(a.interval)


if __name__ == '__main__':
    main()
