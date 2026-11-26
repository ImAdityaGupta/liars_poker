"""Read-only dashboard for repeated coherent continuation-game learning."""
import argparse
from datetime import datetime, timezone
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / 'artifacts/pbs_sog_learning_lab_20261121'
OUT = LAB / 'matrix_cycles_repeat'
RUNS = ['matrix_cycles', 'matrix_cycles_mixed_large', 'matrix_cycles_repeat']
STUDIES = {
    'five_search_20261124': 'Five frozen-M search candidates · 24 Nov',
    'matrix_block_d1_20261124': 'CALL/M block policy: own-D1 evaluation',
    'matrix_structure_20261123': 'CALL/M mechanism tests · 23 Nov',
    'range_iterative_20261123': 'Iterative range-conditioned continuation · 23 Nov',
    'range_leaf_20261123': 'Range-conditioned continuation · 23 Nov',
    'opening_idea_study_20261122': 'Opening and fitting · 22 Nov',
    'last_claim_leaf_20261123': 'Exact continuation · 23 Nov',
}
CANDIDATES = {
    'c1_commit256k': 'C1 · 256k opening, commit to frontier',
    'c2_uniform4': 'C2 · uniform four-ply opening',
    'c3_later64k': 'C3 · 256k opening, later 64k expansions',
    'c4_uniform4_plus1m': 'C4 · four-ply opening + 1M extra edges',
    'c5_grow16': 'C5 · 256k opening, 16 growth stages',
    'block_M_ownD1': 'CALL/M blocks: all current iterates + 8 past particles',
    'explicit': 'Frozen learned M · explicit CALL/M CFR average',
    'mandatory': 'Same learned M · mandatory continuation',
    'greedy_average': 'Same learned M · greedy choice, retained average',
    'greedy_requery': 'Same learned M · greedy requery at average beliefs',
    'zero_explicit': 'Zero-payoff continuation · explicit CALL/M average',
    'mandatory_refit': 'Mandatory continuation · refitted for 4k updates',
    'mandatory_refit_long': 'Mandatory continuation · refitted for 32k updates',
    'prior_folded': 'CALL/M choice fixed at chance-prior ranges',
    'range_iter128_4k': 'Individual PBS · 128 refreshed-belief updates · 4k expansion',
    'range_backward1_4k': 'Individual PBS · one backward pass · 4k expansion',
    'raw4k': 'Existing fit · 4k opening expansion',
    'projected4k': 'Projected fit · 4k opening expansion',
    'projected64k': 'Projected fit · 64k opening expansion',
    'projected256k': 'Projected fit · 256k opening expansion',
    'nov10_exact': 'November 10 exact continuation · 4k expansion',
}
PAGE = ROOT / 'scripts/pbs_sog_matrix_dashboard.html'
_cache = {}


def read(path, fallback=None):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {} if fallback is None else fallback


def rows(path):
    try:
        st = path.stat()
        key = (st.st_size, st.st_mtime_ns)
        if path in _cache and _cache[path][0] == key:
            return _cache[path][1]
        values = []
        for line in path.read_text(encoding='utf-8').splitlines():
            try:
                values.append(json.loads(line))
            except ValueError:
                pass  # An append may be in progress.
        _cache[path] = key, values
        return values
    except OSError:
        return []


def stamp(value):
    try:
        return datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()
    except (TypeError, ValueError, AttributeError):
        return None


def score(row, name, cycle=None, legacy=False):
    a, b = (row['scores'][seat] for seat in ('P1', 'P2'))
    gap = 100 - a['win_percent'] - b['win_percent']
    ci = [part.get('ci95') for part in (a, b)]
    half = math.hypot(*[(c[1]-c[0])/2 for c in ci]) if all(ci) else None
    return dict(name=name, cycle=cycle, legacy=legacy, scores=row['scores'], gap=gap,
                gap_ci=None if half is None else [gap-half, gap+half],
                evaluation_minutes=row.get('seconds', 0)/60)


def frozen(tag, name, cycle=None, legacy=False):
    found = [r for r in rows(LAB/'evaluations'/tag/'evaluations.jsonl')
             if r.get('opponent') == 'D1']
    return score(found[-1], name, cycle, legacy) if found else None


def sample_score(values):
    if not values:
        return None
    mean = statistics.fmean(values)
    half = 1.96 * statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None
    return dict(n=len(values), win_percent=100*mean,
                ci95=None if half is None else [100*(mean-half), 100*(mean+half)])


def five_search_results():
    folder=LAB/'five_search_20261124'
    if not folder.exists():return None
    specs=[('c1_commit256k','opening256k',2,4096),('c2_uniform4','opening4ply',0,4096),
           ('c3_later64k','opening256k',2,65536),('c4_uniform4_plus1m','opening4ply_plus1m',2,4096),
           ('c5_grow16','opening256k_grow16',16,4096)]
    candidates=[]
    for name,opening,passes,later in specs:
        records=rows(folder/name/'matches.jsonl')
        curves={}
        for seat in (0,1):
            values=[r['controlled'] for r in records if r.get('seat')==seat]
            mean=m2=0.;points=[]
            stride=max(8,len(values)//250)
            for n,value in enumerate(values,1):
                delta=value-mean;mean+=delta/n;m2+=delta*(value-mean)
                if n>1 and (n<=8 or n%stride==0 or n==len(values)):
                    half=1.96*math.sqrt(max(0,m2)/(n-1)/n)
                    points.append(dict(n=n,win_percent=100*mean,ci95=[100*(mean-half),100*(mean+half)]))
            curves[f'P{seat+1}']=points
        saved=read(folder/'openings'/opening/'complete.json')
        result=read(folder/name/'result.json')
        candidates.append(dict(name=name,label=CANDIDATES[name],result=result,curves=curves,
            opening=saved.get('metrics',{}),passes=passes,later_edges=later,
            cache_mib=sum(a.get('compressed_bytes',0) for a in saved.get('arrays',{}).values())/2**20))
    fixed=folder/'c4_vs_hybrid152'
    attack=folder/'continuation_attack'
    allocation=LAB/'deviation_allocation_20261124'
    equal=LAB/'equal_edge_allocation_20261124'
    return dict(status=read(folder/'status.json'),queue=read(folder/'queue.json'),
                equal_edges=dict(status=read(equal/'status.json'),queue=read(equal/'queue.json'),
                    rotation=read(equal/'rotation.json'),rotation_status=read(equal/'rotation_status.json'),
                    paired_difference=read(equal/'paired_c2_difference.json'),
                    reference=read(equal/'reference_c2.json'),smoke=read(equal/'equal_edge_smoke.json'),
                    result=read(equal/'adaptive_equal_c2/result.json'),
                    progress=read(equal/'adaptive_equal_c2/opening_progress.json'),
                    opening=read(equal/'adaptive_equal_c2/opening/complete.json').get('metrics',{})),
                allocation=dict(status=read(allocation/'status.json'),queue=read(allocation/'queue.json'),
                    candidates=[dict(name=name,result=read(allocation/name/'result.json'),
                        progress=read(allocation/name/'opening_progress.json'),
                        opening=read(allocation/name/'opening'/'complete.json').get('metrics',{}))
                        for name in ('deviation','deviation_cost')]),
                continuation_attack=dict(status=read(attack/'status.json'),queue=read(attack/'queue.json'),
                    panels=[dict(candidate=c,defender=s,status=read(attack/f'{c}_p{s+1}'/'status.json'),result=read(attack/f'{c}_p{s+1}'/'result.json'),
                                 freeze=read(attack/f'{c}_p{s+1}'/'freeze.json')) for c in ('C4','C2') for s in (0,1)]),
                hybrid_match=dict(status=read(fixed/'status.json'),owner=read(fixed/'owner.json'),result=read(fixed/'result.json')),
                supervisor=read(folder/'supervisor.json'),candidates=candidates,
                validation=read(folder/'validation.json'),
                smoke_count=sum((folder/f'stress_{s[0]}.json').exists() for s in specs))


def diagnostic_results(active):
    """Keep saved comparisons visible and include every appended score.

    Completed result.json files arrive only after both seats finish. Reading
    matches.jsonl also retains the first seat while the second is being scored.
    Missing seats have no gap; extending a completed panel is marked provisional.
    """
    current = active.get('study', active.get('last_study', 'matrix_recipe_screen_20261122'))
    names = list(dict.fromkeys([*STUDIES, current, active.get('last_study', current)]))
    results = []
    for name in names:
        if name=='matrix_blocks_20261123':continue  # Fixed-H152 scores are not own-D1 gaps.
        directory = LAB/name
        status = read(directory/'status.json')
        events = rows(directory/'events.jsonl')
        live = {}
        for event in events:
            candidate = event.get('candidate')
            if candidate and event.get('stage') == 'evaluation' and event.get('score'):
                live.setdefault(candidate, {})[f'P{event["seat"]+1}'] = event['score']
        paths = {p.parent for pattern in ('*/result.json', '*/matches.jsonl') for p in directory.glob(pattern)}
        paths.update(directory/candidate for candidate in live)
        for path in sorted(paths):
            if path.name in ('range_smoke','smoke') or path.name.startswith('smoke_'):
                continue  # Two-game integration check is not a strength panel.
            saved = read(path/'result.json')
            saved_scores = saved.get('scores', {})
            scores = dict(saved_scores)
            records = rows(path/'matches.jsonl')
            for seat in (0, 1):
                key = f'P{seat+1}'
                values = [r['controlled'] for r in records if r.get('seat') == seat and 'controlled' in r]
                incoming = sample_score(values) or live.get(path.name, {}).get(key)
                if incoming and incoming['n'] >= scores.get(key, {}).get('n', 0):
                    scores[key] = incoming
            if not scores:
                continue
            scores = {seat: scores.get(seat) for seat in ('P1', 'P2')}
            provisional = any(not scores[s] or not saved_scores.get(s) or
                              scores[s]['n'] != saved_scores[s]['n'] for s in scores)
            both = all(scores.values())
            gap = 100-sum(s['win_percent'] for s in scores.values()) if both else None
            half = math.hypot(*[(s['ci95'][1]-s['ci95'][0])/2 for s in scores.values()]) if both and all(s.get('ci95') for s in scores.values()) else None
            queue = read(directory/'queue.json')
            running = bool(active.get('phase') == 'studies' and current == name and
                           (status.get('candidate') == path.name and status.get('stage') in ('evaluation','attacker_queries','scoring','opening','opening_samples')
                            or queue.get('candidate') == path.name and queue.get('stage') == 'running'))
            results.append(dict(name=path.name, label=CANDIDATES.get(path.name, path.name),
                study=name, study_label=STUDIES.get(name, name), scores=scores,
                gap=gap, gap_ci=None if half is None else [gap-half, gap+half],
                provisional=provisional, running=running,
                state='Scoring · provisional' if running and provisional else
                      'Partial panel · provisional' if provisional else 'Completed panel',
                target_per_seat=(queue.get('target_per_seat') or status.get('requested')) if running else None,
                last_completed=saved if saved_scores else None))
    return results


def saved_block_progress(folder):
    """Operational completion counts, kept separate from ordered score samples."""
    snapshot = read(folder/'saved_progress.json')
    if not snapshot:
        return None
    request = read(folder/'request.json')
    result = read(folder/'result.json')
    seats = {}
    for seat in ('P1', 'P2'):
        saved = snapshot.get('seats', {}).get(seat, {})
        finished = set(saved.get('finished_indices', []))
        finished.update(int(p.stem.split('_')[-1]) for p in
                        (folder/'records').glob(seat.lower()+'_*.json'))
        included = (result.get('scores', {}).get(seat) or {}).get('n', 0)
        requested = request.get('games', result.get('requested', 128))
        seats[seat] = dict(saved=len(saved.get('saved_indices', [])),
                          finished=len(finished), included=included,
                          requested=requested, remaining=max(0, requested-len(finished)))
    return seats


def block_results():
    directory=LAB/'matrix_blocks_20261123'
    if not directory.exists():return None
    records=rows(directory/'block_M_H152'/'matches.jsonl')
    scores={}
    for seat in (0,1):
        indexed={r['index']:r['controlled'] for r in records if r.get('seat')==seat}
        n=0
        while n in indexed:n+=1
        scores[f'P{seat+1}']=sample_score([indexed[i] for i in range(n)])
    own=LAB/'matrix_block_d1_20261124'
    return dict(status=read(directory/'status.json'),queue=read(directory/'queue.json'),
        scores=scores,config=read(directory/'block_M_H152'/'config.json'),
        own_d1=dict(status=read(own/'status.json'),queue=read(own/'queue.json'),
            result=read(own/'block_M_ownD1'/'result.json'),
            progress=saved_block_progress(own/'block_M_ownD1'),
            request=read(own/'block_M_ownD1'/'request.json')) if own.exists() else None,
        reference=dict(name='A011 / H152 (historical confirmation)',
            P1=dict(n=384,win_percent=51.936,ci95=[51.565,52.307]),
            P2=dict(n=384,win_percent=49.467,ci95=[49.200,49.734])))


def payload():
    now = time.time()
    active = read(LAB/'dashboard_active.json')
    out = LAB/active.get('run', 'matrix_cycles_repeat')
    run_names = list(dict.fromkeys(RUNS+[out.name]))
    panels = []
    first = frozen('matrix_choice_4000_211101_explicit_stableD1', 'Initial fitted model', 0)
    if first:
        panels.append(first)
    metrics, cycle_durations, own_durations = {}, [], []
    for name in run_names:
        events = rows(LAB/name/'events.jsonl')
        grouped = {}
        for event in events:
            cycle = event.get('cycle', event.get('round'))
            if cycle is not None:
                grouped.setdefault(cycle+1, []).append(event)
        for cycle, values in grouped.items():
            fits = [r for r in values if r['stage'] == 'fit']
            deployed = [r for r in values if r['stage'] == 'damped_fit']
            fitted = deployed[-1] if deployed else fits[-1] if fits else {}
            training = next((r for r in values if r['stage'] == 'cycle_complete'), {})
            composition = next((r for r in values if r['stage'] == 'data_composition'), {})
            collect = [r for r in values if r['stage'] == 'collect']
            starts = [stamp(r['utc']) for r in values if r['stage'] == 'cycle_start']
            ends = [stamp(r['utc']) for r in values if r['stage'] == 'evaluation_complete']
            if starts and ends and training.get('new_labels', 0) >= 4000:
                cycle_durations.append(ends[-1]-starts[0])
                if name == out.name:
                    own_durations.append(ends[-1]-starts[0])
            metrics[cycle] = dict(cycle=cycle, labels=training.get('new_labels', 0),
                replay=training.get('replay'), learning_minutes=training.get('seconds', 0)/60,
                collect_minutes=collect[-1]['seconds']/60 if collect else 0,
                label_minutes=composition.get('label_seconds', 0)/60,
                fit_minutes=fits[-1]['seconds']/60 if fits else 0,
                original_before=fits[0].get('original_valid') if fits else None,
                original_after=fitted.get('original_valid'),
                fresh_before=fits[0].get('fresh_valid') if fits else None,
                fresh_after=fitted.get('fresh_valid'),
                train_after=fitted.get('train'))
        for row in rows(LAB/name/'evaluations.jsonl'):
            if row.get('opponent') != 'D1':
                continue
            cycle = row['round']+1
            panels.append(score(row, f'Learning cycle {cycle}', cycle, name == 'matrix_cycles'))
    panels.sort(key=lambda r:r['cycle'])
    for panel in panels:
        met = metrics.get(panel['cycle'], {})
        labels = sum(v.get('labels',0) for k,v in metrics.items() if k<=panel['cycle'])
        minutes = sum(v.get('learning_minutes',0) for k,v in metrics.items() if k<=panel['cycle'])
        panel.update(label_total=labels, learning_minutes=minutes)
        if met:
            met['evaluation_minutes'] = panel['evaluation_minutes']
    controls = [r for r in (
        frozen('hybrid152_calibration_stableD1', 'Hybrid152 reference'),
        frozen('call_direct', 'CALL-only reference', legacy=True)) if r]
    worker = read(out/'worker.json')
    process = 'absent'
    if worker.get('pid'):
        proc = Path(f'/proc/{worker["pid"]}')
        try:
            if b'run_pbs_sog_matrix_cycles.py' in (proc/'cmdline').read_bytes():
                state = (proc/'stat').read_text().rsplit(')', 1)[1].split()[0]
                process = 'paused' if state in ('T', 't') else 'absent' if state == 'Z' else 'running'
        except OSError:
            pass
    status = read(out/'status.json')
    active_events = rows(out/'events.jsonl')
    starts = [r for r in active_events if r['stage'] == 'cycle_start']
    active_cycle = starts[-1]['cycle']+1 if starts else worker.get('first_learning_cycle', 4)
    relevant = [r for r in active_events if r.get('cycle', r.get('round')) == active_cycle-1]
    provisional = {}
    for r in relevant:
        if r['stage'] == 'evaluation':
            provisional[f'P{r["seat"]+1}'] = r['score']
    elapsed = now-stamp(starts[-1]['utc']) if starts else 0
    timing_unmeasured = out.name not in RUNS and not own_durations
    timing_samples = own_durations or cycle_durations
    expected = statistics.median(timing_samples[-3:]) if timing_samples else 50*60
    eta = stamp(starts[-1]['utc'])+expected if starts else None
    if process != 'running' or (eta is not None and eta <= now):
        eta = None
    if timing_unmeasured:
        eta = None
    recipe = read(out/'recipe.json')
    transition = read(out/'collection_transition.json')
    if recipe.get('eval_every',1)>1 and active_cycle%recipe['eval_every'] and process=='running':
        learning=[v['learning_minutes']*60 for v in metrics.values() if v['learning_minutes']>0]
        if learning and eta is not None:eta+=statistics.median(learning[-3:])
    study_dir=LAB/active.get('study',active.get('last_study','matrix_recipe_screen_20261122'))
    study=dict(active=active.get('phase')=='studies',status=read(study_dir/'status.json'),queue=read(study_dir/'queue.json'),results=diagnostic_results(active),
        name=study_dir.name,description=active.get('study_description',''),pause_kind=active.get('pause_kind','boundary'))
    total_labels = sum(r['labels'] for r in metrics.values())
    return dict(time=datetime.now(timezone.utc).isoformat(), process=process, worker=worker,
        status=status, active_cycle=active_cycle, elapsed_minutes=elapsed/60, transition=transition,
        recipe_start_cycle=starts[0]['cycle']+1 if starts and out.name not in RUNS else None,
        expected_cycle_minutes=expected/60, eta_next_utc=eta, recipe=recipe,
        timing_unmeasured=timing_unmeasured,
        panels=panels, controls=controls, blocks=block_results(), five=five_search_results(), metrics=sorted(metrics.values(), key=lambda r:r['cycle']),
        provisional=provisional, total_labels=total_labels, study=study,active_recipe=active,
        minraise=dict(status=read(LAB/'minraise_d1_20261125/status.json'),
                      summary=read(LAB/'minraise_d1_20261125/summary.json')),
        completed_new_cycles=sum(p['cycle'] >= 4 for p in panels),
        disk_free_gib=shutil.disk_usage(LAB).free/2**30)


class Handler(BaseHTTPRequestHandler):
    plotly = None

    def do_GET(self):
        try:
            if self.path.startswith('/api/state'):
                body=json.dumps(payload(), allow_nan=False).encode();kind='application/json';cache='no-store'
            elif self.path.startswith('/plotly.js'):
                if self.plotly is None:
                    from plotly.offline import get_plotlyjs
                    Handler.plotly=get_plotlyjs().encode()
                body=self.plotly;kind='application/javascript';cache='public, max-age=604800'
            else:
                body=PAGE.read_bytes();kind='text/html; charset=utf-8';cache='no-cache'
            zipped='gzip' in self.headers.get('Accept-Encoding', '')
            if zipped:
                body=gzip.compress(body, compresslevel=3)
            self.send_response(200)
            self.send_header('Content-Type',kind);self.send_header('Cache-Control',cache)
            self.send_header('Content-Length',str(len(body)))
            if zipped:self.send_header('Content-Encoding','gzip')
            self.end_headers();self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self,*args):pass


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=18813)
    parser.add_argument('--launch',action='store_true');a=parser.parse_args()
    if a.launch:
        OUT.mkdir(parents=True,exist_ok=True)
        with (OUT/'dashboard.log').open('a') as f:
            p=subprocess.Popen([sys.executable,__file__,'--port',str(a.port)],cwd=ROOT,
                stdout=f,stderr=f,stdin=subprocess.DEVNULL,start_new_session=True)
        print(json.dumps(dict(pid=p.pid,port=a.port)))
    else:
        ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()
