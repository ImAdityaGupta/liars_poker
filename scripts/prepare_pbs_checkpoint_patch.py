"""Bundle only solver checkpoint dependencies and their bounded test harness."""
import json
from pathlib import Path
import tarfile
from scripts.pbs_six_common import sha


def main():
    names=['pbs_checkpoint_schedule','pbs_checkpoint_resume','pbs_direct_checkpoint','pbs_upper_trace',
        'pbs_streaming_opening','pbs_stream_engine','pbs_stream_overlay','pbs_global_children',
        'pbs_child_pages','pbs_gpu_state','pbs_pinned_pool','pbs_state_prefetch','pbs_early_average',
        'pbs_fast_call_backup','pbs_regret_codec','pbs_split_regrets','pbs_row_codec',
        'pbs_game_matmul','pbs_readonly_leaf','pbs_paired_state','pbs_partition_reference',
        'pbs_six_common','pbs_six_frozen_game','pbs_combinatorial_tree',
        'run_pbs_uniform_six','check_pbs_checkpoint_cycle','check_pbs_direct_checkpoint',
        'inspect_uniform_six_hardware']
    p=Path('artifacts/pbs_uniform_six_20261129/checkpoint_cycle_patch.tar.gz')
    with tarfile.open(p,'w:gz') as tar:
        for name in names:tar.add(Path('scripts')/(name+'.py'),arcname='scripts/'+name+'.py',recursive=False)
    print(json.dumps(dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size,files=len(names))))


if __name__=='__main__':main()
