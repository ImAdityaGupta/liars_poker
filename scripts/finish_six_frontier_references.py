"""Laptop-side completion guard for the specifically authorized research rental.

Wait for both 128/seat panels, verify a local results backup, verify the source
manifest and idle GPU, then stop (never destroy) instance63261329. Production
63415361 is never a mutation target. Uses bounded-memory transfers only.
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import paramiko

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'artifacts/pbs_six_frontier_20261201'
REMOTE = '/root/liars_poker'
DEST = f'{REMOTE}/artifacts/pbs_six_frontier_20261201'
INSTANCE = 63261329
SOURCE_HASH = '714a10b426f3b4c2f471b23544aff987d48be1f54351d65aab62b23efbb02f01'
SOURCE = (f'{REMOTE}/artifacts/pbs_uniform_six_20261129/'
          'production_uniform6_fixed10m_20261130/restart/'
          'update_00002580_1796081460544674539/manifest.json')


def status(stage, **kw):
    row = dict(stage=stage, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **kw)
    p = OUT/'reference_finish_status.json'
    q = p.with_suffix('.tmp')
    q.write_text(json.dumps(row, indent=2))
    q.replace(p)
    print(json.dumps(row), flush=True)


def connect():
    c = paramiko.SSHClient()
    c.load_system_host_keys()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect('84.216.160.221', port=40084, username='root',
              key_filename=str(Path.home()/'.ssh/arena_key'),
              look_for_keys=False, allow_agent=False, timeout=20)
    return c


def command(c, text, timeout=180):
    _, out, err = c.exec_command(text, timeout=timeout)
    data = out.read().decode()
    error = err.read().decode()
    if out.channel.recv_exit_status():
        raise RuntimeError(f'Remote command failed: {text}\n{error[-2000:]}')
    return data


def main():
    # A process lock prevents two observers issuing the final stop.
    import msvcrt
    with (OUT/'reference_finish.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        end = time.time()+6*3600
        while True:
            with connect() as c:
                queue = json.loads(command(c, f'cat {DEST}/queue.json'))
            if queue['stage'] == 'reference_matches_complete':
                break
            if queue['stage'] == 'failed':
                raise RuntimeError('Reference queue failed; stop gate not satisfied')
            if time.time() > end:
                raise TimeoutError('Six-hour observer limit reached; no stop performed')
            status('waiting_for_reference_matches', queue=queue['stage'])
            time.sleep(30)

        with connect() as c:
            for panel in ('H152', '2x2_50'):
                for seat in (0, 1):
                    row = json.loads(command(c, f'cat {DEST}/exact/p6/{panel}/p{seat}/score.json'))
                    assert row['n'] == 128 and row['requested'] == 128
                    assert row['policy'] == 'six2580' and row['panel'] == panel and row['seat'] == seat
            assert command(c, f'sha256sum {SOURCE}').split()[0] == SOURCE_HASH
            command(c, f'cd {REMOTE} && /venv/main/bin/python -m scripts.audit_six_frontier_intervals')
            command(c, f'cd {REMOTE} && {DEST}/plot_venv/bin/python -m scripts.plot_six_frontier_report --live')
        status('downloading_verified_results')
        from scripts.fetch_six_frontier_reports import main as fetch
        fetch()

        reports = OUT/'reports'
        for panel in ('H152', '2x2_50'):
            for seat in (0, 1):
                folder = reports/f'exact/p6/{panel}/p{seat}'
                score = json.loads((folder/'score.json').read_text())
                assert score['n'] == 128
                for i in range(128):
                    record = json.loads((folder/f'records/{i:06d}.json').read_text())
                    assert record['index'] == i and record['seat'] == seat and record['right'] == panel
        assert json.loads((reports/'reference_matches_complete.json').read_text())['games_per_seat'] == 128

        with connect() as c:
            s = c.open_sftp()
            extras = [
                ('docs/figures/pbs_six_frontier_references_20261201.png',
                 ROOT/'docs/figures/pbs_six_frontier_references_20261201.png'),
                ('artifacts/pbs_six_frontier_20261201/reference_queue.log',
                 reports/'reference_queue.log'),
            ]
            hashes = []
            for remote, local in extras:
                target = f'{REMOTE}/{remote}'
                assert s.stat(target).st_size < 10*2**20
                expected = command(c, f'sha256sum {target}').split()[0]
                s.get(target, str(local))
                assert hashlib.sha256(local.read_bytes()).hexdigest() == expected
                hashes.append(dict(path=str(local.relative_to(ROOT)), sha256=expected))
            s.close()
            gpu = command(c, 'nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader').strip()
            assert not gpu, f'GPU is not idle; refusing automatic stop: {gpu}'
        receipt = dict(instance=INSTANCE, source_manifest_sha256=SOURCE_HASH,
                       reports=json.loads((reports/'receipt.json').read_text()), extras=hashes,
                       all_512_residual_records_verified=True,
                       note='Full source checkpoint and large playable branches remain on retained remote disk')
        (OUT/'reference_shutdown_backup_verified.json').write_text(json.dumps(receipt, indent=2))
        status('backup_verified_stopping_research', instance=INSTANCE)
        cli = str(ROOT/'.venv/Scripts/vastai.exe')
        assert INSTANCE == 63261329 and INSTANCE != 63415361
        stopped = subprocess.run([cli, 'stop', 'instance', str(INSTANCE)],
                                 capture_output=True, text=True, timeout=60, check=True)
        (OUT/'reference_stop_cli.txt').write_text(stopped.stdout + stopped.stderr)
        for _ in range(24):
            raw = subprocess.run([cli, 'show', 'instances', '--raw'],
                                 capture_output=True, text=True, timeout=60, check=True)
            rows = json.loads(raw.stdout)
            selected = [{k:r.get(k) for k in ('id','actual_status','intended_status','gpu_name')}
                        for r in rows if r['id'] in (INSTANCE, 63415361)]
            (OUT/'reference_stop_instances.json').write_text(json.dumps(selected, indent=2))
            research = next(r for r in selected if r['id'] == INSTANCE)
            if research['actual_status'] in ('exited', 'stopped') and research['intended_status'] == 'stopped':
                status('research_stopped_disk_retained', instances=selected, backup=receipt)
                return
            time.sleep(5)
        raise TimeoutError('Stop requested; final instance state has not yet been confirmed')


if __name__ == '__main__':
    try:
        main()
    except Exception:
        import traceback
        status('completion_guard_failed', traceback=traceback.format_exc())
        raise
