"""Read saved overnight results and publish the interruption accurately.

No solver, learner, or CUDA work is launched by this report script.
"""
import json
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.pbs_matrix_extension import ROOT, TRAIN
from scripts.report_pbs_matrix_extension import render
from scripts.run_pbs30 import atomic_json

D1 = Path('artifacts/pbs_n006_d1_20261116')
OUT = Path('artifacts/pbs_overnight_review_20261117')
REPORT = Path('docs/experiments/showdown_rank6/2026-11-16_21-50-00_5v5_n006_hidden_iteration_d1.md')


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = read(ROOT/'results.json')
    health = read(D1/'cuda_health_20261117.json')
    assert health is not None
    jobs = []
    for job in read(ROOT/'queue.json')['jobs']:
        if job == 'gate': continue
        data = read(ROOT/(job+'.json'))
        jobs.append(dict(job=job, completed=data is not None,
                         seconds=None if data is None else data['seconds']))
    info = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), jobs=jobs,
        completed_matchups=sum(r['complete'] for r in results), planned_matchups=10,
        matrix_status=read(ROOT/'status.json'), matrix_supervisor=read(ROOT/'supervisor.json'),
        d1_queue=read(D1/'queue.json'), d1_results=read(D1/'results.json'),
        learner_status=read(TRAIN/'status.json'), cuda_health=health)
    atomic_json(OUT/'review.json', info)
    lines = ['### 17 November overnight review', '',
        'Nine of ten scheduled matchups completed: seven additional cells since the previous chat update. '
        'Each has 128 trajectories per seat; 2,304 scored trajectories across the nine cells. '
        'The older historical cells remain labelled separately.', '',
        '| Completed job | Minutes |', '|---|---|']
    for job in jobs:
        if job['completed']: lines.append(f'| {job["job"]} | {job["seconds"]/60:.1f} |')
    lines += ['',
        'The last completed matchup was HALF0–A011 at 04:39 UTC. The final CALL4–A011 job '
        'reached the end of its first opening pass at 05:11 UTC, with no completed trajectories saved. '
        'Its in-memory opening work must be recomputed. The six completed jobs will be skipped on resume.', '',
        '**Interpretation:** HALF0 remains a strong no-network reference: 50.53% '
        '[50.08,50.99] against H152 and 49.63% [48.95,50.31] against A011. '
        'N006 scores 50.14% [49.80,50.47] against H152, 49.60% [49.16,50.04] against A011, '
        'and 49.50% [48.80,50.20] directly against HALF0. These data do not establish that '
        'the learned correction improves strength. Against H152, N006 is particularly weaker '
        'in its P2 seat (49.02% versus HALF0’s 50.10%); its P1 point estimate is slightly higher. '
        'CALL4 scores 49.57% [49.22,49.92] against H152. Different search horizons and budgets '
        'mean this is a comparison of complete agents, not an isolated baseline ablation.', '',
        '**Interruption:** all experiment processes were absent when inspected. The container '
        'started at 09:19:58 UTC; the last experiment event was 05:11:36 UTC. The saved logs '
        'do not establish why it originally stopped. Both nvidia-smi and an actual PyTorch '
        'CUDA allocation failed after the restart. Disk has about 67 GiB free, so this '
        'is not the experiment’s disk-space guard.', '',
        '**D1 and learning:** N006 D1 never began, including its queued GPU parity gate. '
        'There are no new D1 scores. Learning also never resumed: the saved checkpoint remains '
        'at 56,927 new labels, seven student fits, and one completed collection cycle plus '
        'partial progress in the next. No CPU fallback was started.', '',
        'The intended remaining order is CALL4–A011, bounded N006 D1, then checkpoint resume '
        'of learning. Restoring a working CUDA device is required first.']
    (OUT/'notes.md').write_text('\n'.join(lines)+'\n', encoding='utf8')
    note = ROOT/'notes.md'; existing = note.read_text() if note.exists() else ''
    marker = '### 17 November overnight review'
    if marker in existing: existing = existing.split(marker)[0].rstrip()
    note.write_text(existing+'\n\n'+'\n'.join(lines)+'\n', encoding='utf8')
    if not health['probe_passed']:
        state = dict(kind='blocked_cuda', job='pair_CALL4_A011', utc=info['utc'],
                     reason='No experiment processes; CUDA allocation failed after container restart')
        atomic_json(ROOT/'supervisor.json', state)
        atomic_json(D1/'queue.json', dict(kind='blocked_cuda', utc=info['utc'],
            reason=state['reason'], next=['finish CALL4-A011', 'N006 D1', 'resume dense learner']))
        atomic_json(OUT/'runtime.json', dict(kind='blocked_cuda', **health))
    else: state = read(ROOT/'supervisor.json')
    render(results, state, plot=True)
    text = REPORT.read_text(encoding='utf8')
    marker = '### 17 November: pilot not reached'
    if marker not in text:
        with REPORT.open('a', encoding='utf8') as f:
            f.write('\n\n'+marker+'\n\nThe matrix finished 9/10 cells before the interruption. '
                'The D1 coordinator was still waiting, so neither its GPU validation nor scoring began. '
                'Learning has not resumed. On review, the restarted VM is reachable but CUDA allocation '
                'fails. The queued pilot and saved learner checkpoint remain intact.\n')
    print(json.dumps(info, indent=2))


if __name__ == '__main__': main()
