"""Bundle the narrowly scoped portable kernel benchmark patch."""
import json
from pathlib import Path
import tarfile
from scripts.pbs_six_common import sha


def main():
    names = ['benchmark_pbs_h100.py', 'pbs_h100_commands.py', 'pbs_fast_call_backup.py',
             'check_pbs_h100_compute.py', 'check_pbs_h100_recapture.py',
             'queue_pbs_5090_kernels.py', 'pbs_phase_timer.py']
    target = Path('artifacts/pbs_uniform_six_20261129/5090_kernel_patch.tar.gz')
    with tarfile.open(target, 'w:gz') as archive:
        for name in names:
            archive.add(Path('scripts') / name, arcname='scripts/' + name, recursive=False)
    print(json.dumps(dict(archive=str(target), bytes=target.stat().st_size, sha256=sha(target))))


if __name__ == '__main__':
    main()
