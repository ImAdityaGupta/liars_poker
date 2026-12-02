"""Exercise final build, score, resume and precision entry points on fixtures."""
import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
import argparse
import shutil
from scripts.pbs_continuation_study import OUT,read,atomic,event,clean

def build_smoke():
    from scripts import pbs_final_build as b
    from scripts.run_pbs_continuation_policy import load
    from scripts.pbs_final_study import recipe
    from scripts.pbs_large_tree import LargeTree
    from scripts import run_pbs_large_overnight as telemetry
    # The fixture starts at claim57 to exercise real growth cheaply; it is
    # deliberately not the game's opening, so opening-category telemetry
    # (validated on the full-size tree separately) does not apply here.
    telemetry.opening_telemetry=lambda engine:{}
    reports=[]
    for arm in ('dense','game'):
        folder=OUT/f'final_checks/build_{arm}';folder.mkdir(parents=True,exist_ok=True)
        ident=dict(engineering_fixture=1,arm=arm)
        cfg=recipe();cfg['opening'].update(extra_edges=256,stages=2,selection_updates=8,updates=32)
        b.FINAL=folder;b.identity=lambda:ident;b.recipe=lambda:cfg
        b.load=lambda kind,count:load(kind,128)
        b.LargeTree=lambda k,last,actor,device,depth,ext:LargeTree(k,57,actor,device,depth,ext)
        b.build();first=read(folder/'opening/complete.json');b.build()
        assert read(folder/'opening/complete.json')==first
        result=read(folder/'build_complete.json');assert result['passed']
        reports.append(dict(arm=arm,metrics=result['metrics']))
        # Disposable test output, never an experiment policy.
        shutil.rmtree(folder);clean()
    atomic(OUT/'final_checks/build_pipeline.json',dict(passed=True,reports=reports))
    event(stage='final_build_pipeline_passed')

def evaluation_smoke():
    from scripts import pbs_final_evaluate as e
    from scripts.run_pbs_continuation_policy import folder_for
    from scripts.pbs_final_study import recipe
    # Reuse one already-validated opening. All new scores go in an isolated
    # fixture directory, never production panels or architecture selection.
    folder=OUT/'final_checks/eval_pipeline';folder.mkdir(parents=True,exist_ok=True)
    opening=folder_for('game',128)/'opening';ident=read(opening/'complete.json')['identity']
    target=folder/'opening'
    if not target.exists():target.symlink_to(opening,target_is_directory=True)
    original=e.players
    bundle=original('game',128,opening,ident)
    e.players=lambda:bundle;e.identity=lambda:dict(arm='game',engineering_fixture=1)
    e.FINAL=folder
    e.attackers(2)
    before=[p.stat().st_mtime_ns for p in sorted(folder.glob('n*/records/*.json'))]
    e.attackers(2)
    assert before==[p.stat().st_mtime_ns for p in sorted(folder.glob('n*/records/*.json'))]
    e.matches(2);e.matches(2);e.precision()
    for n in (0,1,2):
        assert len(list((folder/f'n{n}/records').glob('*.json')))==4
        assert read(folder/f'n{n}/result.json')['scores']['P1']['n']==2
    for name in ('G50','H152'):assert read(folder/f'matches/{name}/result.json')['n']==2
    assert read(folder/'precision/result.json')
    atomic(OUT/'final_checks/evaluation_pipeline.json',dict(passed=True,attack_records=12,match_records=8,
        idempotent=True,precision=True))
    event(stage='final_evaluation_pipeline_passed')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['build','evaluate']);a=p.parse_args()
    if a.task=='build':build_smoke()
    else:evaluation_smoke()
