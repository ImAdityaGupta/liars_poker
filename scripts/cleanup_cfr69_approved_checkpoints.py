import argparse
from datetime import datetime, timezone
import json
from pathlib import Path


OLD = {
    'cfr69_lr_screen_20261013': ('prefix', 'L1', 'L3', 'L10'),
    'cfr69_edge_allocation_20261014': ('E42', 'E82', 'E43', 'E20'),
}
SMOKE = (
    'cfr69_lr_smoke_gpu', 'cfr69_lr_smoke_gpu_small',
    'cfr69_edge_smoke_20261014', 'cfr69_edge_rotation_smoke_20261014',
    'cfr69_allocation_screen_smoke_20261014', 'cfr69_allocation_real_smoke_20261014',
)


def approved_paths(root):
    root = root.resolve()
    paths = [root / experiment / arm / 'latest_checkpoint.pt'
             for experiment, arms in OLD.items() for arm in arms]
    for directory in SMOKE:
        paths.extend((root / directory).rglob('*checkpoint*.pt*'))
    selected = []
    for path in paths:
        if path.is_file():
            if path.is_symlink() or path.resolve() != path or not path.resolve().is_relative_to(root):
                raise ValueError(f'Unsafe deletion target: {path}')
            selected.append(path)
    return sorted(set(selected))


def main():
    parser = argparse.ArgumentParser(description='Delete only explicitly approved old/smoke checkpoint files')
    parser.add_argument('--artifact-root', type=Path, required=True)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    root = args.artifact_root.resolve()
    paths = approved_paths(root)
    rows = [{'path': str(path.relative_to(root)), 'bytes': path.stat().st_size} for path in paths]
    record = {'utc': datetime.now(timezone.utc).isoformat(), 'files': rows,
              'total_bytes': sum(row['bytes'] for row in rows), 'applied': args.apply}
    if args.apply:
        destination = root / 'cfr69_allocation_screen_20261014' / 'approved_checkpoint_cleanup.json'
        destination.write_text(json.dumps(record, indent=2))
        for path in paths:
            path.unlink()
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
