import json
from scripts.run_showdown_rotation import next_boundary, ALLOCATIONS
from scripts.run_showdown_rotation import remaining_visit_seconds
from scripts.run_showdown_rotation import visit_recipe
from scripts.run_showdown_rotation import active_allocations


def test_resumed_fork_without_publication_uses_manifest_cadence(tmp_path):
    (tmp_path/'summary.json').write_text(json.dumps({'iteration':37408}))
    (tmp_path/'manifest.json').write_text(json.dumps({'settings':{'snapshot_iterations':1000}}))
    assert next_boundary(tmp_path)==38000
    (tmp_path/'publication_loop.json').write_text(json.dumps({'boundary':38000}))
    assert next_boundary(tmp_path)==38000


def test_hybrid45_fresh_ramp_and_rotation(tmp_path):
    from pathlib import Path
    names = ['5v4-hybrid', '4v5-hybrid']
    (tmp_path/'active_allocations.json').write_text(json.dumps(dict(allocations=names)))
    assert active_allocations(tmp_path) == tuple(names)
    for name, hands in zip(names, [(5,4), (4,5)]):
        cfg = json.loads(Path(f'configs/neural_cfr_plus/showdown_rank6_{name}.json').read_text())
        assert (cfg['spec']['hand_size'], cfg['spec']['hand_size_p2']) == hands
        assert cfg['hybrid_prefix_moves'] == 4
        assert visit_recipe(cfg, 100) == (cfg, None)
        for iteration, edges in [(0,1000000),(500,2000000),(1500,4000000),(4000,8000000)]:
            assert scheduled_edge_target(cfg, iteration) == edges


def test_fresh44_queue_and_recipe(tmp_path):
    from pathlib import Path
    names = ['4v4-hybrid', '2v5-hybrid']
    (tmp_path/'active_allocations.json').write_text(json.dumps(dict(allocations=names)))
    assert active_allocations(tmp_path) == tuple(names)
    cfg = json.loads(Path('configs/neural_cfr_plus/showdown_rank6_4v4-hybrid.json').read_text())
    assert (cfg['spec']['hand_size'], cfg['spec']['hand_size_p2']) == (4, 4)
    assert cfg['hybrid_prefix_moves'] == 4
    assert visit_recipe(cfg, 100) == (cfg, None)
    assert scheduled_edge_target(cfg, 0) == 1000000
    assert scheduled_edge_target(cfg, 500) == 2000000
    assert scheduled_edge_target(cfg, 1500) == 4000000


def test_hybrid34_queue_and_recipe(tmp_path):
    from pathlib import Path
    names=['3v4-hybrid','4v3-hybrid']
    (tmp_path/'active_allocations.json').write_text(json.dumps(dict(allocations=names)))
    assert active_allocations(tmp_path)==tuple(names)
    for name,hands in zip(names,[(3,4),(4,3)]):
        cfg=json.loads(Path(f'configs/neural_cfr_plus/showdown_rank6_{name}.json').read_text())
        assert (cfg['spec']['hand_size'],cfg['spec']['hand_size_p2'])==hands
        assert cfg['hybrid_prefix_moves']==4
        assert visit_recipe(cfg,100)==(cfg,None)
        assert scheduled_edge_target(cfg,499)==1000000
        assert scheduled_edge_target(cfg,500)==2000000
        assert scheduled_edge_target(cfg,1500)==4000000


def test_four_hybrid_rotation_preserves_each_ramp(tmp_path):
    from pathlib import Path
    names=['2v3-hybrid','2v4-hybrid','4v2-hybrid','3v3-hybrid']
    (tmp_path/'active_allocations.json').write_text(json.dumps(dict(allocations=names)))
    assert active_allocations(tmp_path)==tuple(names)
    for name in names:
        cfg=json.loads(Path(f'configs/neural_cfr_plus/showdown_rank6_{name}.json').read_text())
        assert [cfg['spec']['hand_size'],cfg['spec']['hand_size_p2']]==list(map(int,name.removesuffix('-hybrid').split('v')))
        assert cfg['hybrid_prefix_moves']==4
        assert visit_recipe(cfg,80)==(cfg,None)
        assert scheduled_edge_target(cfg,499)==1000000
        assert scheduled_edge_target(cfg,500)==2000000
        assert scheduled_edge_target(cfg,1500)==4000000


def test_active_subset_preserves_historical_schedule(tmp_path):
    import pytest
    assert active_allocations(tmp_path) == ALLOCATIONS
    path = tmp_path/'active_allocations.json'
    path.write_text(json.dumps({'allocations':['3v3','2v4','4v2']}))
    assert active_allocations(tmp_path) == ('3v3','2v4','4v2')
    assert visit_recipe({}, 9)[1] is None
    assert visit_recipe({}, 17)[1] == 4000000
    hybrid={'hybrid_prefix_moves':4,'snapshot_iterations':500,'edge_target':1000000}
    assert visit_recipe(hybrid,50)==(hybrid,None)
    for names in ([], ['3v3','3v3'], ['invalid']):
        path.write_text(json.dumps({'allocations':names}))
        with pytest.raises(ValueError):
            active_allocations(tmp_path)


def test_four_million_starts_on_third_cycle_without_changing_base_config():
    config={'snapshot_iterations':500,'edge_target':1000000}
    for visit in range(10):
        effective,override=visit_recipe(config,visit)
        assert effective['snapshot_iterations']==1000
        assert override is None
    for visit in (10,11,14,15,50):
        effective,override=visit_recipe(config,visit)
        assert effective['snapshot_iterations']==500
        assert override==4000000
        assert effective['snapshot_iterations']*override==2000000000
    assert config=={'snapshot_iterations':500,'edge_target':1000000}


def test_pause_preserves_unused_visit_budget():
    assert remaining_visit_seconds({}, 4500) == 4500
    assert remaining_visit_seconds(dict(stage='paused', visit_deadline_unix=5000, updated_unix=2000), 4500) == 3000
    assert remaining_visit_seconds(dict(stage='paused', visit_deadline_unix=5000, updated_unix=5010), 4500) == 0
from liars_poker.training.cfr_plus_69 import scheduled_edge_target


def test_resume_keeps_incomplete_publication(tmp_path):
    (tmp_path/'summary.json').write_text(json.dumps({'iteration': 500}))
    (tmp_path/'publication_loop.json').write_text(json.dumps({'boundary': 500, 'stage': 'paused'}))
    assert next_boundary(tmp_path) == 500
    (tmp_path/'publication_loop.json').write_text(json.dumps({'boundary': 1000, 'stage': 'paused'}))
    assert next_boundary(tmp_path) == 1000


def test_new_and_interrupted_training_boundaries(tmp_path):
    assert next_boundary(tmp_path) == 500
    (tmp_path/'summary.json').write_text(json.dumps({'iteration': 734}))
    assert next_boundary(tmp_path) == 1000


def test_all_allocations_share_edge_publication_schedule():
    from pathlib import Path
    for name in ALLOCATIONS:
        cfg = json.loads(Path(f'configs/neural_cfr_plus/showdown_rank6_{name}.json').read_text())
        assert [cfg['spec']['hand_size'], cfg['spec']['hand_size_p2']] == list(map(int, name.split('v')))
        assert cfg['root_weights'] == [1, 1]
        assert cfg['snapshot_iterations'] == 500
        assert scheduled_edge_target(cfg, 499) == 1000000
        assert scheduled_edge_target(cfg, 500) == 2000000
