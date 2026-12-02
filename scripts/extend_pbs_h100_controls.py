"""Append the profile-driven CALL optimization before benchmark shutdown."""
import json
from scripts.pbs_six_common import OUT,atomic

folder=OUT/'h100_full_tuned_v1';inbox=folder/'requests'
stops=[p for p in inbox.glob('*.json') if json.loads(p.read_text())['kind']=='stop']
if len(stops)!=1:raise RuntimeError('Expected one pending stop')
stop=stops[0];start=int(stop.stem)
if (folder/f'{stop.stem}_done.json').exists() or (folder/'complete.json').exists():raise RuntimeError('Already stopped')
commands=[dict(kind='check_fast_calls'),dict(kind='fast_calls',enabled=True),
          dict(kind='measure',label='direct_call_backup',updates=4),
          dict(kind='fast_calls',enabled=False),dict(kind='measure',label='direct_call_control',updates=3),
          dict(kind='fast_calls',enabled=True),dict(kind='measure',label='direct_call_repeat',updates=4),dict(kind='stop')]
for i in range(1,len(commands)):atomic(inbox/f'{start+i:03d}.json',commands[i])
atomic(stop,commands[0])
print(json.dumps(dict(extended=True,first=start,commands=commands)))
