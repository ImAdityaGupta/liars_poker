"""Enable only configurations validated on the paused production checkpoint."""
import fcntl,json,sys
from pathlib import Path
ROOT=Path('/root/liars_poker');sys.path.insert(0,str(ROOT))
from scripts.showdown_four_meta_core import read_json,write_json
root=ROOT/'artifacts/showdown_2v5_meta_20261031'
with (root/'owner.lock').open('a') as lock,(root/'rotation_owner.lock').open('a') as outer:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(outer,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert read_json(root/'cfr_deterministic_check_20261101.json')['bitwise_equal']
    assert read_json(root/'cfr_gpu_diagnostic_20261101.json')[-1]['update_check']
    assert read_json(root/'checkpoint_compression_20261101.json')['exact_tensor_roundtrip']
    config=read_json(root/'config.json');write_json(root/'config_before_cfr_optimization_20261101.json',config)
    config.update(eval_games=1048576,gather_workers=16,column_layout='columns',
                  gpu_single_column=True,compressed_checkpoints=True)
    write_json(root/'config.json',config)
    print(json.dumps(config),flush=True)
