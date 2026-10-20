from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import shlex
import subprocess


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


class CheckpointStorage:
    def __init__(self, root, host, port, key, remote_root):
        self.root = root.resolve()
        self.remote_root = remote_root
        self.remote = f'root@{host}'
        self.ssh = ['ssh', '-i', str(key), '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', '-p', str(port), self.remote]
        self.scp = ['scp', '-q', '-i', str(key), '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', '-P', str(port)]
        self.rsync = ['rsync', '--partial', '--append-verify', '--timeout=120', '--info=progress2',
                      '-e', shlex.join(['ssh', '-i', str(key), '-o', 'BatchMode=yes',
                                      '-o', 'ConnectTimeout=10', '-o', 'ServerAliveInterval=15',
                                      '-o', 'ServerAliveCountMax=3', '-p', str(port)])]

    def transfer(self, source, destination):
        subprocess.run(self.rsync + [source, destination], check=True)

    def restore(self, arm):
        directory = self.root / arm
        final = directory / 'latest_checkpoint.pt.gz'
        marker = directory / 'remote_checkpoint.json'
        if final.exists() or not marker.exists():
            return
        metadata = json.loads(marker.read_text())
        if shutil.disk_usage(self.root).free < metadata['bytes'] + 16 * 1024**3:
            raise OSError('Not enough trainer disk to restore the rolling checkpoint safely')
        staged = final.with_name(final.name + '.download')
        self.transfer(self.remote + ':' + metadata['remote_path'], str(staged))
        if fingerprint(staged) != metadata['sha256']:
            raise ValueError('Downloaded checkpoint hash differs; remote copy is preserved')
        os.replace(staged, final)

    def make_room(self):
        files = sorted(self.root.glob('*/latest_checkpoint.pt.gz'), key=lambda path: path.stat().st_size, reverse=True)
        for path in files:
            if shutil.disk_usage(self.root).free >= 24 * 1024**3:
                break
            arm = path.parent.name
            size = path.stat().st_size
            remote_path = f'{self.remote_root}/{arm}.pt.gz'
            command = (f'cd /root/liars_poker && /venv/main/bin/python scripts/cfr69_checkpoint_storage.py '
                       f'--root {self.remote_root} --required-bytes {size}')
            subprocess.run(self.ssh + [command], check=True, timeout=30)
            self.transfer(str(path), self.remote + ':' + remote_path + '.upload')
            result = subprocess.run(self.ssh + [f'cd /root/liars_poker && /venv/main/bin/python scripts/cfr69_checkpoint_storage.py --commit {remote_path}.upload'],
                                    check=True, capture_output=True, text=True, timeout=180)
            metadata = json.loads(result.stdout)
            if fingerprint(path) != metadata['sha256']:
                raise ValueError('Transferred checkpoint hash differs; trainer copy is preserved')
            marker = path.parent / 'remote_checkpoint.json'
            staged = marker.with_suffix('.tmp')
            staged.write_text(json.dumps(metadata))
            os.replace(staged, marker)
            if path.resolve().parent.parent != self.root:
                raise ValueError('Checkpoint is outside the intended run root')
            path.unlink()
            print(f'[checkpoint archived remotely] {arm}', flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path)
    parser.add_argument('--required-bytes', type=int)
    parser.add_argument('--commit', type=Path)
    args = parser.parse_args()
    if args.commit:
        final = args.commit.with_suffix('')
        metadata = {'sha256': fingerprint(args.commit), 'bytes': args.commit.stat().st_size,
                    'remote_path': str(final)}
        os.replace(args.commit, final)
        print(json.dumps(metadata))
    else:
        args.root.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(args.root).free < args.required_bytes + 6 * 1024**3:
            raise OSError('Evaluator disk cannot safely store another atomic checkpoint')


if __name__ == '__main__':
    main()
