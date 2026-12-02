"""Final bounded hardware-decision benchmark after recapture correctness passed."""
import json
from pathlib import Path
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT,atomic


def main():
    assert json.loads((OUT/'h100_recapture_gate'/'complete.json').read_text())['passed']
    tag='h100_full_tuned_v2';folder=OUT/tag
    commands=[dict(kind='child_resident',gib=24),dict(kind='fast_calls',enabled=True),
        dict(kind='measure',label='direct_calls_resident_children',updates=4),
        dict(kind='fast_calls',enabled=False),dict(kind='measure',label='direct_call_control',updates=3),
        dict(kind='fast_calls',enabled=True),dict(kind='measure',label='direct_call_repeat',updates=3),
        dict(kind='transport',slots=2,normalize=False,predecode=False),
        dict(kind='parent_resident',mode='compressed',gib=20),dict(kind='measure',label='combined_best',updates=4),dict(kind='stop')]
    with Path('/root/h100_decision.log').open('w') as log:
        child=subprocess.Popen([sys.executable,'-u','-m','scripts.benchmark_pbs_h100','--tag',tag,
            '--target-nodes','1200000','--pool-gib','192','--control'],stdout=log,stderr=subprocess.STDOUT)
        while not (folder/'ready.json').exists():
            if child.poll() is not None:raise RuntimeError('Full benchmark stopped during setup')
            time.sleep(5)
        for i,spec in enumerate(commands):atomic(folder/'requests'/f'{i:03d}.json',spec)
        if child.wait()!=0:raise RuntimeError('Full benchmark stopped; retain results and inspect log')
    print(json.dumps(dict(passed=True,tag=tag)))


if __name__=='__main__':main()
