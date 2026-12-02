"""Sequential, read-only metadata requests for the selected preservation set."""
import subprocess
import sys
from pathlib import Path

BASE=Path('artifacts/six_retirement_plan_20261201/61054688')
QUERIES={
    'h074': 'artifacts/pbs55_20261105/reference74k_import',
    'five': 'artifacts/pbs_sog_learning_lab_20261121/five_search_20261124',
    'fit512': 'artifacts/pbs_sog_learning_lab_20261121/continuation_games_20261126/fit512',
    'pbs18early': 'artifacts/pbs18_20261103',
    'legacy': 'artifacts/pbs_pairwise_matrix_20261113',
}
if __name__ == '__main__':
    for label,path in QUERIES.items():
        output=BASE/(label+'_files_20261202.txt')
        if output.exists(): continue
        print('Reading '+label+' metadata',flush=True)
        subprocess.run([sys.executable,'-m','scripts.inspect_stopped_vast_files','61054688',
                        'ls -lR /root/liars_poker/'+path,'--output',str(output)],check=True,timeout=420)
