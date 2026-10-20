"""Run the CFR-69 opening meta-iteration cycle for a fixed wall-clock window.

Designed to run inside tmux on the 5090. Completed tables and solves are
resumable; JSON status and JSONL events are flushed after every stage.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path('/root/liars_poker')
RUN = ROOT / 'artifacts/cfr69_meta_20261020'
DATA = ROOT / 'artifacts/cfr69_opening_rollout_bench_20261020'
PYTHON = sys.executable
DURATION_HOURS = 8
SOLVE_ITERATIONS = 2000
TABLE_REPS = 8
HISTORY_BATCH = 32

started = datetime.now(timezone.utc)
deadline = started + timedelta(hours=DURATION_HOURS)
manifest_path = RUN / 'unattended_manifest.json'
status_path = RUN / 'unattended_latest_status.json'
events_path = RUN / 'unattended_progress.jsonl'


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def record(event, **fields):
    row = {'utc': utcnow(), 'event': event, **fields}
    with events_path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(row) + '\n')
        f.flush()
        os.fsync(f.fileno())
    print(json.dumps(row), flush=True)


def status(stage, **fields):
    data = {'updated_utc': utcnow(), 'started_utc': started.isoformat(),
            'deadline_utc': deadline.isoformat(), 'stage': stage, **fields}
    tmp = status_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    tmp.replace(status_path)


def command(label, args, timeout=None):
    record('stage_started', stage=label, command=args)
    t0 = time.monotonic()
    result = subprocess.run(args, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=timeout)
    output = result.stdout
    # Keep child output in the durable run log as well as the tmux log.
    with (RUN / 'unattended_8h.log').open('a', encoding='utf-8') as f:
        f.write(f'\n--- {label} (exit {result.returncode}) ---\n{output}\n')
        f.flush()
    if result.returncode:
        record('stage_failed', stage=label, exit_code=result.returncode,
               seconds=time.monotonic() - t0, tail=output[-4000:])
        raise RuntimeError(f'{label} failed with exit {result.returncode}')
    try:
        parsed = json.loads(output.strip().splitlines()[-1])
    except Exception:
        parsed = {'output_tail': output[-2000:]}
    record('stage_complete', stage=label, seconds=time.monotonic() - t0,
           result=parsed)
    return parsed


def table_dir(index):
    if index == 0:
        return DATA / 'table_depth1_R0_grouped_h32_8'
    return RUN / f'table_R{index}_grouped_h32_8'


def is_complete(index):
    p = table_dir(index) / 'status.json'
    if not p.exists():
        return False
    try:
        return json.loads(p.read_text()).get('status') == 'complete'
    except Exception:
        return False


def evaluate(policy_index, responder_index):
    table = table_dir(responder_index)
    result = command(f'eval_P{policy_index}_vs_R{responder_index}', [
        PYTHON, '-u', 'scripts/evaluate_cfr69_meta_d1_table.py', '--table', str(table),
        '--opening-policy', str(RUN / f'iteration_{policy_index-1:02d}/opening_policy.npy')])
    status('idle_between_iterations', last_evaluation={
        'policy': policy_index, 'responder': responder_index, **result})
    return result


def solve_next(meta_index):
    # meta_index=i solves P_(i+1), using B, J, Call, and every R_0..R_i.
    out = RUN / f'iteration_{meta_index:02d}'
    if (out / 'summary.json').exists() and (out / 'opening_policy.npy').exists():
        record('reuse_completed_solve', meta_iteration=meta_index)
        return
    args = [PYTHON, '-u', 'scripts/solve_cfr69_meta_iteration.py',
            '--base', str(DATA / 'base_policy'), '--iterations', str(SOLVE_ITERATIONS),
            '--meta-iteration', str(meta_index), '--output', str(out)]
    for name, path in [('B', DATA / 'table_blueprint_8/values.npy'),
                       ('J', DATA / 'table_j_8/values.npy'),
                       ('Call', DATA / 'table_depth1_R0_grouped_h32_8/always_call_exact.npy')]:
        args += ['--table', f'{name}={path}']
    for ri in range(meta_index + 1):
        if not is_complete(ri):
            raise RuntimeError(f'R{ri} is not complete; cannot solve P{meta_index+1}')
        args += ['--table', f'R{ri}={table_dir(ri) / "values.npy"}']
    command(f'solve_P{meta_index+1}', args)


def collect(meta_index):
    # R_(i+1) is a depth-one response to P_(i+1)'s opening beliefs.
    responder_index = meta_index + 1
    out = table_dir(responder_index)
    policy = RUN / f'iteration_{meta_index:02d}/opening_policy.npy'
    if is_complete(responder_index):
        record('reuse_completed_table', responder=responder_index)
        return
    args = [PYTHON, '-u', 'scripts/collect_cfr69_opening_table_batched.py',
            '--base', str(DATA / 'base_policy'), '--depth1-responder',
            '--batch-responder', '--responder-history-batch-size', str(HISTORY_BATCH),
            '--opening-policy', str(policy), '--opening-stop', '69', '--reps', str(TABLE_REPS),
            '--output', str(out)]
    command(f'collect_R{responder_index}', args)
    command(f'validate_R{responder_index}', [PYTHON, '-u',
            'scripts/validate_cfr69_opening_table.py', str(out)])


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    manifest = {'instance_id': '55757575', 'gpu': 'RTX 5090',
                'started_utc': started.isoformat(), 'deadline_utc': deadline.isoformat(),
                'duration_hours': DURATION_HOURS, 'solve_iterations': SOLVE_ITERATIONS,
                'table_reps': TABLE_REPS, 'responder_history_batch_size': HISTORY_BATCH,
                'policy_definition': 'P_i changes only the opening; later P1 play is blueprint',
                'responder_definition': 'depth-one full-game responder with P_i opening beliefs',
                'logs': str(events_path)}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    record('run_started', **manifest)
    status('starting', **manifest)
    try:
        # R2 and P2 were already completed before this unattended supervisor starts.
        if not is_complete(2):
            raise RuntimeError('Expected already-running R2 table is not complete')
        command('validate_R2', [PYTHON, '-u', 'scripts/validate_cfr69_opening_table.py',
                                str(table_dir(2))])
        evaluate(2, 2)
        meta_index = 2
        while datetime.now(timezone.utc) < deadline:
            if not is_complete(meta_index):
                raise RuntimeError(f'R{meta_index} missing before solve')
            solve_next(meta_index)
            collect(meta_index)
            evaluate(meta_index + 1, meta_index + 1)
            record('iteration_cycle_complete', meta_iteration=meta_index,
                   policy=meta_index + 1, responder=meta_index + 1)
            meta_index += 1
        record('deadline_reached', next_meta_iteration=meta_index)
        status('deadline_reached', last_completed_meta_iteration=meta_index - 1)
    except BaseException as exc:
        record('run_stopped_with_error', error=repr(exc), traceback=traceback.format_exc())
        status('error', error=repr(exc))
        raise
    finally:
        record('run_finished', finished_utc=utcnow())


if __name__ == '__main__':
    main()
