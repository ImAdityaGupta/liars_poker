"""Read-only, compact status of the bounded 21 November learning laboratory."""
import json,subprocess
from pathlib import Path
OUT=Path(__file__).resolve().parents[1]/'artifacts/pbs_sog_learning_lab_20261121'
print('Laboratory processes:')
for line in subprocess.check_output(['ps','-eo','pid,stat,etime,args'],text=True).splitlines():
    if ('scripts/' in line and any(x in line for x in ('sog_lab','sog_query','sog_neural','sog_raw','sog_seat','sog_avg','sog_learning_lab','sog_small_cycles','sog_envelope','sog_matrix','sog_call_floor','sog_choice','sog_range','sog_hand','last_claim_learning'))) and 'status_pbs' not in line:print(line)
print('\nLatest finite-study states:')
for name in ('expanded','output_screen','neural_teacher','coverage','simultaneous','augmentation','query_coverage_fit','raw_loss','avg_teacher','envelope_fit','floor_fit','matrix_fit','matrix_choice_fit','hand_messages'):
    path=OUT/(name+'_status.json')
    if path.exists():
        r=json.loads(path.read_text());keep={k:r[k] for k in ('utc','stage','arch','model','algorithm','dataset','cycle','step','completed','requested','last','updates','seconds','inputs') if k in r}
        if r.get('stage')=='failed':keep['error']=r.get('error')
        print(name,json.dumps(keep))
for path in sorted(OUT.glob('cycles_*/status.json')):
    r=json.loads(path.read_text());print(path.parent.name,json.dumps(r))
for path in sorted(OUT.glob('last*claim*/status.json')):
    r=json.loads(path.read_text());print(path.parent.name,json.dumps(r))
print('\nFrozen-policy own-D1 panels:')
for folder in sorted((OUT/'evaluations').glob('*')):
    path=folder/'evaluations.jsonl'
    if path.exists():
        for line in path.read_text().splitlines():
            r=json.loads(line)
            if r['opponent']!='D1':continue
            p1,p2=r['scores']['P1'],r['scores']['P2']
            print(folder.name,json.dumps(dict(P1=p1,P2=p2,gap_pp=100-p1['win_percent']-p2['win_percent'],seconds=r['seconds'])))
    elif (folder/'status.json').exists():
        r=json.loads((folder/'status.json').read_text());print(folder.name,json.dumps({k:r[k] for k in ('utc','stage','seat','completed','score','update','updates') if k in r}))
        if (folder/'events.jsonl').exists():
            for line in reversed((folder/'events.jsonl').read_text().splitlines()):
                q=json.loads(line)
                if q.get('stage')=='evaluation':
                    print(' latest score',json.dumps({k:q[k] for k in ('utc','seat','completed','score')}));break
