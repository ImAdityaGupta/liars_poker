"""CPU-only queue configuration checks, run on the Linux VM before launch."""
from queue_showdown_more_meta import next_config

config = dict(max_meta=4, updates=2000, deals=32768, max_column_ram_gib=48,
              snapshot_every=500, seed=20261031, replicas=8, eval_games=1048576)
updated = next_config(config, 129636499456)
assert config['max_meta'] == 4 and config['snapshot_every'] == 500
assert updated['max_meta'] == 8 and updated['max_column_ram_gib'] == 88
assert updated['snapshot_every'] == 2000
for key in ('updates', 'deals', 'seed', 'replicas', 'eval_games'):
    assert updated[key] == config[key]
try:
    next_config(config, 64 * 2**30)
except AssertionError:
    pass
else:
    raise AssertionError('The queue must reject an insufficient host memory limit')
print('Queue checks passed: both-seat worker recipe preserved, full-menu RAM guard verified.')
