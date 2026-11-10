"""Preserve the chosen optimizer; start fresh learning counters on B-only replay."""
import sys,json,argparse,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_query_learning import Replay,subset
from scripts.run_pbs30 import save,atomic_json


def main(a):
    screen=Path(a.screen);model=screen/f'{a.candidate}.pt'
    chosen=torch.load(model,map_location='cpu',weights_only=False)
    source=torch.load(a.source,map_location='cpu',weights_only=False)
    replay=Replay();replay.load_state_dict(source['replay'])
    replay.data=subset(replay.data,replay.data['birth']>0)
    replay.data['birth']-=source['active']['round']
    initial=dict(model=chosen['model'],optimizer=chosen['optimizer'],model_config=chosen['model_config'],
        replay=replay.state_dict(),source_round=source['active']['round'],source_checkpoint=a.source,
        selected_candidate=a.candidate,screen_result=chosen['result'],episodes=2048)
    match=screen/'matches'/a.candidate/'result.json'
    if match.exists():
        r=json.loads(match.read_text());assert r['label']=='initial'
        initial.update(evaluations=[r],active=dict(round=0,targets=0,query_targets=0,training_seconds=0.,evaluation_seconds=r['seconds']))
    save(screen/'selected_initial.pt',initial)
    tuning=json.loads((screen/f'{a.candidate}_tuning.json').read_text())
    tuning['initial_match_batches']=tuning['selected_batches']
    tuning['selected_batches']=[min([r for r in tuning['rows'] if r.get('last')==last
        and not r.get('oom') and r['peak_gib']<24],key=lambda r:r['ms_root_update'])['batch']
        for last in (8,30,52)]
    tuning['selection_rule']='Fastest measured throughput below24GiB; adapt down to actual cohort size'
    atomic_json(screen/'selected_tuning.json',tuning)
    atomic_json(screen/'selection.json',dict(candidate=a.candidate,config=chosen['model_config'],replay_rows=len(replay.data['last']),
        source_round=source['active']['round'],reason=a.reason,baseline_match_imported=match.exists()))
    print((screen/'selection.json').read_text())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--candidate',required=True);p.add_argument('--reason',required=True)
    p.add_argument('--screen',default='artifacts/pbs55_representation_screen_20261110')
    p.add_argument('--source',default='artifacts/pbs55_representation_source_20261110/checkpoint.pt');main(p.parse_args())
