import json
from scripts.monitor_pbs55_feature_comparison import preparation,monitor


def test_comparison_keeps_each_branch_and_marks_saved_initial_score(tmp_path):
    cold=tmp_path/'cold';warm=tmp_path/'pbs55_call_features_20261109'
    matches=tmp_path/'pbs55_pipeline_20261109/matches'
    matches.mkdir(parents=True);cold.mkdir();warm.mkdir()
    for folder,r in ((cold,2),(warm,20)):
        (folder/'summary.json').write_text(json.dumps({'active':{'round':r},'training':[],
            'evaluations':[{'round':r,'label':'check1','updates':4096}]}))
        (folder/'status.json').write_text(json.dumps({'kind':'paused' if r==20 else 'collecting'}))
    for model in ('cold_all_residual','warm_all'):
        (matches/f'{model}_summary.json').write_text(json.dumps({'evaluations':[
            {'updates':1,'balanced_win_percent':49},
            {'updates':2,'balanced_win_percent':46 if model.startswith('cold') else 49}]}))
    result=preparation({},cold)
    arms=result['feature_comparison']
    assert [a['active']['round'] for a in arms]==[2,20]
    assert [a['evaluations'][0]['balanced_win_percent'] for a in arms]==[46,49]
    assert all(a['evaluations'][0]['round']==0 and a['evaluations'][0]['updates']==4096 for a in arms)
    assert arms[1]['status']['kind']=='paused'
    assert len(arms[0]['evaluations'])==2
    assert 'function draw(){drawComparison();drawDataDiagnostics();' in monitor.HTML
