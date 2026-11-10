"""Read-only breakdown of older experiment files, excluding active series."""
import collections
import json
import os
from pathlib import Path

ROOT = Path('/root/liars_poker/artifacts')
NAMES = ['cfr69_lr_screen_20261013', 'cfr69_allocation_screen_20261014',
         'cfr69_edge_allocation_20261014', 'cfr69_regret_weight_stage_a_20261015',
         'cfr69_unit_weight_overnight_20261015', 'cfr69_plateau_forks_20261016',
         'cfr69_suffix_repeat_fork_20261018', 'cfr69_suffix_repeat_24m_20261018',
         'cfr69_suffix_repeat_early_24m_20261018', 'cfr69_meta_20261020',
         'cfr69_start_depth3_pilot_20261021', 'cfr69_nested_value_pilot_20261021',
         'cfr69_fixed_p1_smoke_v2_20261025', 'cfr69_panel200_first_only_20261021',
         'cfr69_guarded_first_response_v2_20261020']
result = []
for name in NAMES:
    groups = collections.Counter()
    seen = set()
    largest = []
    for directory, _, files in os.walk(ROOT / name):
        for filename in files:
            path = Path(directory) / filename
            stat = path.stat()
            inode = (stat.st_dev, stat.st_ino)
            if inode in seen:
                continue
            seen.add(inode)
            relative = path.relative_to(ROOT / name)
            if 'snapshots' in relative.parts:
                category = 'snapshots'
            elif 'current_policy_observer' in relative.parts:
                category = 'current_policy_observer'
            elif relative.parts[0].startswith('table_'):
                category = 'opening_continuation_tables'
            elif filename.endswith(('.log', '.json', '.jsonl', '.csv', '.md')):
                category = 'logs_and_metadata'
            elif filename.endswith(('.tgz', '.tar.zst', '.tar.gz')):
                category = 'archives'
            else:
                category = 'other_artifacts'
            groups[category] += stat.st_blocks * 512
            largest.append((stat.st_size, str(relative)))
    result.append(dict(run=name, bytes=sum(groups.values()), categories=dict(groups),
                       largest=sorted(largest, reverse=True)[:5]))
print(json.dumps(result, indent=2))
