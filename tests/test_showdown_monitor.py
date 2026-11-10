import json
from liars_poker.eval.neural_run_monitor import payload


def test_compact_payload_retains_every_score_and_training_extrema():
    from scripts.monitor_showdown_rotation import compact_view
    curve=[dict(iteration=i,edges=[i%100,100-i%100],cumulative_sampled_claim_edges=i*1000000) for i in range(6200)]
    curve[3111]['edges']=[9000,-9000]
    scores=[dict(iteration=i*500,target_p1_win=.456789123,low=.001,high=.002,
                 policy='/unneeded/path',spec={'ranks':6}) for i in range(60)]
    source=dict(training_curve=curve,evaluations=scores,comparison=dict(label='baseline',evaluations=scores))
    result=compact_view(source)
    assert len(result['training_curve'])<=256
    assert result['training_curve'][0]==curve[0] and result['training_curve'][-1]==curve[-1]
    assert curve[3111] in result['training_curve']
    assert len(result['evaluations'])==60
    assert result['evaluations'][5]['target_p1_win']==.456789123
    assert 'policy' not in result['evaluations'][5]
    assert result['comparison']['evaluations']==result['evaluations']
    assert len(source['training_curve'])==6200  # No mutation of source records.


def test_cached_views_refresh_without_per_request_work(tmp_path,monkeypatch):
    import gzip
    import scripts.monitor_showdown_rotation as monitor
    calls=[]
    monkeypatch.setattr(monitor,'gpu_status',lambda:calls.append('gpu') or {'utilization_percent':42})
    def fake_data(root,selected,games,machine=None):
        calls.append(selected)
        return dict(selected=selected,gpu=machine,iteration=len(calls))
    monkeypatch.setattr(monitor,'data',fake_data)
    games=['2v3-hybrid','4v2-hybrid']
    (tmp_path/'rotation.json').write_text(json.dumps(dict(allocation=games[0])))
    cache=monitor.ViewCache(tmp_path,games);cache.refresh()
    assert calls==['gpu',*games]
    raw,compressed=cache.responses['/views']
    assert gzip.decompress(compressed)==raw
    assert json.loads(raw)['active']==games[0]
    before=list(calls)
    for _ in range(10):assert json.loads(cache.responses[games[1]][0])['selected']==games[1]
    assert calls==before
    (tmp_path/'rotation.json').write_text(json.dumps(dict(allocation=games[1])))
    cache.refresh()
    assert json.loads(cache.responses['active'][0])['selected']==games[1]


def test_baseline_does_not_parse_training_or_poll_gpu(tmp_path,monkeypatch):
    import liars_poker.eval.neural_run_monitor as core
    from scripts.monitor_showdown_rotation import data
    baseline=tmp_path/'4v2';baseline.mkdir()
    seen=[]
    monkeypatch.setattr(core,'training_rows',lambda path:seen.append(path) or [])
    monkeypatch.setattr(core,'gpu_status',lambda:(_ for _ in ()).throw(AssertionError('Unwanted GPU poll')))
    view=data(tmp_path,'4v2-hybrid',['4v2-hybrid'],machine={})
    assert seen==[tmp_path/'4v2-hybrid/training.jsonl']
    assert view['comparison']['evaluations']==[]


def test_two_game_hybrid_dashboard(tmp_path):
    from scripts.monitor_showdown_rotation import data,page
    games=['3v4-hybrid','4v3-hybrid']
    html=page(games,60)
    assert '60 minutes per visit' in html
    assert '75 minutes per visit' not in html
    assert 'value="2v3"' not in html
    view=data(tmp_path,'active',games)
    assert view['selected']=='3v4-hybrid'
    assert [r['name'] for r in view['allocations']]==games


def test_hybrid_comparison_uses_parked_neural_scores(tmp_path):
    from scripts.monitor_showdown_rotation import data, page
    output=tmp_path/'2v3'/'sampled_evaluation'/'00000500i'
    output.mkdir(parents=True)
    (output/'summary.json').write_text(json.dumps(dict(iteration=500,
        p_first=.55,p_second=.6,exploitability_estimate=.15,
        cumulative_sampled_claim_edges=123456,seat_ci95=[[.54,.56],[.59,.61]])))
    view=data(tmp_path,'2v3-hybrid')
    baseline,=view['comparison']['evaluations']
    assert baseline['cumulative_sampled_claim_edges']==123456
    assert abs(baseline['target_p1_win']-.4)<1e-12
    assert 'comparison' not in data(tmp_path,'2v4')
    assert page().count('points:baseline.map')==3


def test_rotation_follows_active_game_and_shows_failed_preflight(tmp_path):
    from scripts.monitor_showdown_rotation import data,page
    (tmp_path/'rotation.json').write_text(json.dumps(dict(allocation='2v4',stage='running')))
    (tmp_path/'errors.jsonl').write_text(json.dumps(dict(allocation='2v3-hybrid',error='test preflight failure'))+'\n')
    view=data(tmp_path,'active')
    assert view['selected']=='2v4'
    assert next(r for r in view['allocations'] if r['name']=='2v3-hybrid')['stage']=='Preflight failed; retry next visit'
    assert 'value="active" selected' in page()


def test_new_hybrids_overlay_their_own_neural_run(tmp_path):
    from scripts.monitor_showdown_rotation import data
    for name in ('2v4','4v2','3v3'):
        output=tmp_path/name/'sampled_evaluation'/'00000500i'
        output.mkdir(parents=True)
        (output/'summary.json').write_text(json.dumps(dict(iteration=500,p_first=.55,
            p_second=.6,exploitability_estimate=.15,seat_ci95=[[.54,.56],[.59,.61]])))
        view=data(tmp_path,name+'-hybrid')
        assert view['comparison']['label']==name+' neural (parked)'
        assert len(view['comparison']['evaluations'])==1
    assert 'comparison' not in data(tmp_path,'3v4-hybrid')


def test_monitor_reports_target_seats_and_reverses_intervals(tmp_path):
    output = tmp_path / "sampled_evaluation" / "00000500i"
    output.mkdir(parents=True)
    (output / "summary.json").write_text(json.dumps({
        "iteration": 500, "p_first": .55, "p_second": .60,
        "cumulative_sampled_claim_edges": 95_000_000,
        "seat_ci95": [[.54, .56], [.59, .61]], "exploitability_estimate": .15,
    }))
    (tmp_path / "training.jsonl").write_text(json.dumps({
        "iteration": 500, "cumulative_sampled_claim_edges": 95_000_000,
        "sampled_claim_edges_by_player": [120_000, 80_000],
    }) + "\n")
    view = payload(tmp_path)
    row, = view["evaluations"]
    assert row["cumulative_sampled_claim_edges"] == 95_000_000
    assert view["training_curve"][0]["cumulative_sampled_claim_edges"] == 95_000_000
    assert abs(row["target_p1_win"] - .40) < 1e-12
    assert abs(row["target_p2_win"] - .45) < 1e-12
    assert all(abs(a-b) < 1e-12 for a, b in zip(row["target_p1_ci95"], [.39, .41]))
    assert all(abs(a-b) < 1e-12 for a, b in zip(row["target_p2_ci95"], [.44, .46]))


def test_monitor_combines_saved_run_and_continuation(tmp_path):
    history = tmp_path / "history"
    current = tmp_path / "current"
    for run, iteration in ((history, 2000), (current, 2500)):
        output = run / "sampled_evaluation" / str(iteration)
        output.mkdir(parents=True)
        (output / "summary.json").write_text(json.dumps({
            "iteration": iteration, "p_first": .5, "p_second": .5,
            "exploitability_estimate": .02,
        }))
        (run / "training.jsonl").write_text(json.dumps({
            "iteration": iteration, "cumulative_sampled_claim_edges": iteration * 200000,
            "sampled_claim_edges_by_player": [100000, 100000],
        }) + "\n")
    view = payload(current, history_run=history, target_iteration=4000)
    assert [row["iteration"] for row in view["evaluations"]] == [2000, 2500]
    assert [row["iteration"] for row in view["training_curve"]] == [2000, 2500]
    assert view["target_iteration"] == 4000
