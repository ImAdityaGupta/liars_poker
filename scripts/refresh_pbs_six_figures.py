"""Refresh all seven production figures and their MD summaries; no training changes."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'artifacts/pbs_uniform_six_20261129'
DOC = ROOT / 'docs/experiments/showdown_rank6/2026-11-30_04-40-00_fixed_six_ply_production.md'
SNAP = ROOT / 'docs/data/pbs_six_average_reset_20261130.json'
AUDIT = BASE / 'production_dynamics_review.json'
REMOTE = '/root/liars_poker/artifacts/pbs_uniform_six_20261129'
TAG = 'production_uniform6_fixed10m_20261130'


def run(command, timeout=240):
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                            encoding='utf-8', errors='replace', timeout=timeout)
    if result.returncode:
        raise RuntimeError(f'{command[0]} failed ({result.returncode}):\n{result.stderr}\n{result.stdout}')
    return result.stdout


def replace_block(text, name, body):
    start, end = f'<!-- {name}:start -->', f'<!-- {name}:end -->'
    pattern = re.escape(start) + r'.*?' + re.escape(end)
    text, count = re.subn(pattern, lambda _: start+'\n'+body+'\n'+end, text, flags=re.S)
    if count != 1:
        raise ValueError(f'Expected exactly one {name} marker block in {DOC.name}')
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cached', action='store_true', help='Replot saved local data; no SSH or fresh audit')
    parser.add_argument('--host', default='113.150.232.222')
    parser.add_argument('--port', type=int, default=42208)
    parser.add_argument('--key', type=Path, default=Path.home()/'.ssh/arena_key')
    args = parser.parse_args()
    BASE.mkdir(parents=True, exist_ok=True)
    if not args.cached:
        print('1/3 Refreshing CPU-only trace audit on the VM (training keeps running)...', flush=True)
        common = ['-F', 'NUL' if sys.platform=='win32' else '/dev/null', '-i', str(args.key),
                  '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15']
        endpoint = 'root@'+args.host
        run(['ssh', *common, '-p', str(args.port), endpoint,
             "cd /root/liars_poker && CUDA_VISIBLE_DEVICES='' /venv/main/bin/python "
             f'-m scripts.audit_pbs_six_dynamics {REMOTE}/{TAG} {REMOTE}/production_dynamics_review.json'])
        # Fetch audit first and then telemetry; align both to the audit's committed prefix.
        for remote, local in [('production_dynamics_review.json', AUDIT),
                              (TAG+'/training.jsonl', BASE/'production_review_training.jsonl')]:
            temp = local.with_suffix(local.suffix+'.download')
            run(['scp', '-C', *common, '-P', str(args.port), endpoint+':'+REMOTE+'/'+remote, str(temp)])
            if local==AUDIT:
                json.loads(temp.read_text())
            temp.replace(local)
        audit = json.loads(AUDIT.read_text())
        end = audit['source_updates']
        by_update = {}
        lines = (BASE/'production_review_training.jsonl').read_text().splitlines()
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if i==len(lines)-1:  # Writer may still be appending its last line.
                    continue
                raise
            if row['update']<=end:
                by_update[row['update']] = row
        if end not in by_update:
            raise RuntimeError('Telemetry has not reached the audited update; rerun shortly.')
        history = []
        for _, r in sorted(by_update.items()):
            history.append(dict(update=r['update'], seconds=r['seconds_per_update'],
                average=r['average']['categories'], current=r['current']['categories'],
                claims={k:r[k]['claim_percent'][:12] for k in ('average','current')}))
        snapshot = dict(utc=by_update[end]['utc'], reset_after=2262, history=history)
        SNAP.write_text(json.dumps(snapshot, indent=2), encoding='utf-8')
    snapshot = json.loads(SNAP.read_text(encoding='utf-8-sig'))
    audit = json.loads(AUDIT.read_text())
    end = snapshot['history'][-1]['update']
    if audit['source_updates'] != end:
        raise RuntimeError('Root and response data have different end updates. Run without --cached to refresh both.')
    error = audit['average_validation_max_pp']
    if error is None or error>0.001:
        raise RuntimeError(f'CPU average audit did not pass: max error {error} percentage points')
    now = datetime.now(timezone.utc).strftime('%d %B %Y, %H:%M UTC')
    body = (f'**All seven figures refreshed on {now}, through update {end:,}.**\n'
        f'Source telemetry: {snapshot["utc"]}. The new averaging window contains '
        f'**{end-snapshot["reset_after"]:,} updates**.\n'
        'Includes overview/speed, reset detail, combined ranks, individual high-card\n'
        'and pair panels, recent oscillation and first responses. Historical prose\n'
        'below retains its dated findings. Every average chart marks the reset after 2,262.\n'
        f'CPU-only response audit: {audit["seconds"]:.2f} seconds; root average agreement\n'
        f'within {error:.8f} percentage points. Training is not modified by this command.')
    text = replace_block(DOC.read_text(encoding='utf-8'), 'figure-refresh', body)
    table = [f'At update **{end:,}**, using the restarted average:', '',
             '| P1 opening | P2 call | P2 higher high card | P2 pair | P2 two pair or higher |',
             '|---|---:|---:|---:|---:|']
    for r in audit['history'][-1]['average']:
        if r['claim'] not in ('high1','high6','pair3','pair4','pair5','pair6'):
            continue
        vals = [('<0.001%' if 0<r[k]<.001 else f'{r[k]:.2f}%') for k in ('call','high','pair','higher')]
        table.append('| '+r['claim'].capitalize()+' | '+' | '.join(vals)+' |')
    text = replace_block(text, 'response-refresh', '\n'.join(table))
    print(f'2/3 Rendering seven figures through update {end:,}...', flush=True)
    for script in ('plot_pbs_six_average_reset.py','plot_pbs_six_overview.py','plot_pbs_six_dynamics.py'):
        run([sys.executable, str(ROOT/'scripts'/script)], timeout=300)
    # Preserve edits made while plotting; replace only the two generated blocks.
    text = replace_block(DOC.read_text(encoding='utf-8'), 'figure-refresh', body)
    text = replace_block(text, 'response-refresh', '\n'.join(table))
    DOC.write_text(text, encoding='utf-8')
    print(f'3/3 Done: {DOC}\nAll seven PNG/SVG pairs refreshed; training unchanged.', flush=True)


if __name__=='__main__':
    try:
        main()
    except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
        print(f'Refresh failed: {exc}\nNo training process was changed. Fix the connection/error and rerun.', file=sys.stderr)
        sys.exit(1)
