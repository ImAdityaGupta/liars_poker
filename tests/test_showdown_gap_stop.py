import json
from scripts.showdown_gap_stop import retire_if_goal_met
from scripts.run_showdown_rotation import active_allocations, next_active_index


def setup_score(run, iteration, gap, games=1048576, depth=1, ready=True):
    snapshot = f'{iteration:08d}i'
    folder = run/'sampled_evaluation'/snapshot
    folder.mkdir(parents=True, exist_ok=True)
    (folder/'summary.json').write_text(json.dumps(dict(iteration=iteration,
        exploitability_estimate=gap, games_per_seat=games, depth=depth)))
    if ready:
        publication = run/'snapshots'/snapshot
        publication.mkdir(parents=True, exist_ok=True)
        (publication/'READY.json').write_text('{}')


def test_only_complete_latest_d1_publication_stops(tmp_path):
    (tmp_path/'stop_when_gap.json').write_text(json.dumps(dict(gap=.005)))
    setup_score(tmp_path, 500, .003, games=65536)
    assert not retire_if_goal_met(tmp_path)
    setup_score(tmp_path, 500, .003, depth=2)
    assert not retire_if_goal_met(tmp_path)
    setup_score(tmp_path, 500, .003)
    setup_score(tmp_path, 1000, .007)
    assert not retire_if_goal_met(tmp_path)
    setup_score(tmp_path, 1500, .005)
    assert retire_if_goal_met(tmp_path, 1500)
    setup_score(tmp_path, 2000, .02)
    assert retire_if_goal_met(tmp_path)  # First crossing is permanent.


def test_no_rule_no_stop_and_unpublished_not_used(tmp_path):
    setup_score(tmp_path, 500, .001, ready=False)
    assert not retire_if_goal_met(tmp_path)
    (tmp_path/'stop_when_gap.json').write_text(json.dumps(dict(gap=.005)))
    assert not retire_if_goal_met(tmp_path)


def test_rotation_skips_retired_and_handles_everyone_retired(tmp_path):
    names=['2v4-hybrid','3v3-hybrid','2v5-hybrid','5v2-hybrid']
    (tmp_path/'active_allocations.json').write_text(json.dumps(dict(allocations=names)))
    (tmp_path/names[0]).mkdir()
    (tmp_path/names[0]/'stopped_at_gap_goal.json').write_text('{}')
    active=active_allocations(tmp_path)
    assert active==tuple(names[1:])
    assert next_active_index(names,names[0],active)==0
    assert next_active_index(names,names[-1],active)==0
    for name in names[1:]:
        (tmp_path/name).mkdir()
        (tmp_path/name/'stopped_at_gap_goal.json').write_text('{}')
    assert active_allocations(tmp_path)==()
    assert next_active_index(names,names[0],())==0


def test_five_card_configs():
    from pathlib import Path
    for name, hands in [('3v5-hybrid',(3,5)),('5v3-hybrid',(5,3))]:
        c=json.loads(Path(f'configs/neural_cfr_plus/showdown_rank6_{name}.json').read_text())
        assert (c['spec']['hand_size'],c['spec']['hand_size_p2'])==hands
        assert c['hybrid_prefix_moves']==4
        assert c['snapshot_iterations']==500
