"""Request safe queue boundaries and the authorized publication cadence."""
import json
from pathlib import Path
import sys
import time
base=Path('/root/liars_poker/artifacts')
role=sys.argv[1]
if role=='55':
    path=base/'showdown_rank6_hybrid34_20261029/5v5-hybrid/publication_interval.json'
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps({'iterations':2000,'requested_unix':time.time(),'reason':'User requested O4/evaluation every 2000 updates'}));tmp.replace(path)
    print('5v5: next publication cadence 2000, after the pending boundary')
elif role=='45':
    root=base/'showdown_rank6_hybrid45_20261031'
    print((root/'rotation.json').read_text())
    (root/'PAUSE').touch()
    print('Requested clean queue pause for matched 4v5 forks; 5v4 will remain parked')
elif role=='meta':
    root=base/'showdown_2v5_meta_20261031'
    print((root/'status.json').read_text())
    for name in ('PAUSE_ROTATION','PAUSE_MORE_META','PAUSE_LONG_SOLVE'):(root/name).touch()
    print('Requested safe meta pause for measured CFR audit')
