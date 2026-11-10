"""Refresh current Showdown rows from fresh local caches; never run evaluations."""
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def get(port, route):
    with urlopen(f'http://localhost:{port}/{route}', timeout=15) as response:
        return json.load(response)


def score(value, interval):
    return f'{100*value:.4f}% [{100*interval[0]:.4f}, {100*interval[1]:.4f}]'


def main():
    ports = (18805, 18806, 18807)
    caches = {p: get(p, 'local-status') for p in ports}
    for port, status in caches.items():
        assert status.get('last_success') and time.time()-status['last_success'] < 120, (port, status)
        assert status.get('error') is None, (port, status)
    bundles = {p: get(p, 'views') for p in ports}
    selected = {}
    for port in (18805, 18806):
        for name, data in bundles[port]['views'].items():
            rows = [r for r in data.get('evaluations', []) if r.get('games_per_seat', 0) >= 1048576]
            if rows:
                selected[name] = max(rows, key=lambda r: r['iteration'])
    meta = bundles[18807]['views']['meta']
    evidence = dict(retrieved_utc=datetime.now(timezone.utc).isoformat(), caches=caches,
                    latest=selected, meta_comparisons=meta['comparisons'], meta_status=meta['status'],
                    meta_followup=meta.get('followup'))
    out = ROOT/'docs/data/showdown_progress_20261101_latest.json'
    out.write_text(json.dumps(evidence, indent=2), encoding='utf-8')
    path = ROOT/'docs/explainers/showdown_rank6_progress.md'
    text = path.read_text(encoding='utf-8')
    for name, row in selected.items():
        first, second = name.split('-')[0].split('v')
        state = 'Training' if name in ('5v5-hybrid', '5v4-hybrid', '4v5-hybrid') else 'Parked'
        replacement = f'| {first} | {second} | {state}; hybrid O4 at {row["iteration"]:,} | '
        replacement += score(row['target_p1_win'], row['target_p1_ci95']) + ' | '
        replacement += score(row['target_p2_win'], row['target_p2_ci95'])
        replacement += f' | {100*row["exploitability_estimate"]:.3f}% [{100*row["low"]:.3f}%, {100*row["high"]:.3f}%] | Direct D1 |'
        text, count = re.subn(rf'^\| {first} \| {second} \|.*$', lambda _: replacement, text, flags=re.M)
        assert count == 1, name
    marker = '## Coverage\n'
    note = ('\nLatest table refresh: **' + evidence['retrieved_utc'][:16].replace('T', ' ') + ' UTC**. '
            'Current-game rows use the latest completed evaluation with at least '
            '**1,048,576 games per seat**, excluding partial evaluations. '
            '[Saved numerical evidence](../data/showdown_progress_20261101_latest.json).\n')
    text = re.sub(r'\nLatest table refresh:.*?\n', '\n', text)
    text = text.replace(marker, marker+note)
    start_marker = '<!-- CURRENT_META_SCORES -->'
    end_marker = '<!-- END_CURRENT_META_SCORES -->'
    lines = [start_marker, '', '**2v5 meta update:** the main row retains the frozen25k hybrid reference. '
             'Latest completed results for each seat and attack are below; rows can refer to '
             'different candidates while final diagnostics are pending. Each uses1,048,576 games. '
             'These are not head-to-head scores.', '',
             '| Target seat | Attack | Latest completed candidate | Target wins [95% sampling CI] |',
             '| --- | --- | ---: | ---: |']
    for seat in (0, 1):
        for key, label in (('direct', 'Own D1'), ('strong', 'Optimized start + own frozen D1')):
            rows = [c[key] for c in meta['comparisons'] if c['target'] == seat and c.get(key)
                    and c[key]['games'] >= 1048576]
            row = max(rows, key=lambda r: r['iteration'])
            lines.append(f'| P{seat+1} | {label} | {row["iteration"]} | '
                         + score(row['win_rate'], [row['low'], row['high']]) + ' |')
    lines += ['', 'Both seats have rounds5--8 queued after the separate8k-solve comparison. '
              'New rounds continue the original2k meta line and retain the full growing menu. '
              '[Meta dashboard](http://localhost:18807).', '', end_marker]
    block = '\n'.join(lines)
    if start_marker in text:
        text = re.sub(re.escape(start_marker)+r'.*?'+re.escape(end_marker), lambda _: block, text, flags=re.S)
    else:
        anchor = '\n**3v2 precision completed:**'
        assert anchor in text
        text = text.replace(anchor, '\n'+block+'\n'+anchor)
    if '5v5-hybrid' in selected:
        text = text.replace('**15 of 16 allocations have evaluated policies.**', '**16 of 16 allocations have evaluated policies.**')
        text = text.replace('The fourteen non-4v4 evaluated allocations', 'The fifteen non-4v4 evaluated allocations')
    path.write_text(text, encoding='utf-8')
    print(json.dumps(dict(evidence=str(out), updated={k:v['iteration'] for k,v in selected.items()})))


if __name__ == '__main__':
    main()
