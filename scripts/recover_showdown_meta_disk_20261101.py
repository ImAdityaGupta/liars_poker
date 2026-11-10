"""Delete only the explicitly approved completed checkpoints and failed temp."""
import fcntl
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path('/root/liars_poker/artifacts/showdown_2v5_meta_20261031').resolve()
NAMES = ['attack_p2_00', 'p2_01', 'attack_p1_00', 'p1_01',
         'attack_p2_01', 'p2_02', 'attack_p1_01']


def main():
    with (ROOT/'owner.lock').open('a') as lock, (ROOT/'rotation_owner.lock').open('a') as outer:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(outer, fcntl.LOCK_EX | fcntl.LOCK_NB)
        retained = ROOT/'solves/p1_02/checkpoint.pt'
        # Validate the previous atomic save's ZIP directory without loading GBs.
        with zipfile.ZipFile(retained) as z:
            assert any(n.endswith('/data.pkl') for n in z.namelist())
        paths = []
        for name in NAMES:
            run = ROOT/'solves'/name
            complete = json.loads((run/'complete.json').read_text())
            policy = Path(complete['policy'])
            assert (policy/'READY.json').exists() and (policy/'hybrid_prefix.pt').exists()
            paths.append(run/'checkpoint.pt')
        paths.append(ROOT/'solves/p1_02/checkpoint.tmp')
        for p in paths:
            assert p.resolve().is_relative_to(ROOT/'solves') and p != retained
        removed = []
        for p in paths:
            if p.exists():
                size = p.stat().st_size
                p.unlink()
                removed.append(dict(path=str(p), bytes=size))
        result = dict(removed=removed, retained=str(retained),
                      free_bytes=shutil.disk_usage(ROOT).free)
        (ROOT/'disk_recovery_20261101.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result))


if __name__ == '__main__':
    main()
