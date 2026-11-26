from scripts.run_pbs_depth_learning import parse_args


def args(arm,*extra):
    return parse_args(['--out','unused','--arm',arm,'--opponent','reference',*extra])


def test_strong_profile_is_consistent_across_collection_and_eval():
    a,b=args('A','--strong'),args('B','--strong')
    assert (a.episodes,b.episodes)==(8192,4096)
    for cfg in (a,b):
        assert (cfg.updates,cfg.opening_updates,cfg.eval_updates)==(4096,4096,4096)
        assert (cfg.replay_capacity,cfg.recent_rows)==(300000,75000)
        assert cfg.opponent_tag=='showdown_5v5_152000'
        assert not cfg.smoke


def test_old_recipe_and_explicit_smoke_caps_still_work():
    old=args('A')
    assert (old.updates,old.opening_updates,old.replay_capacity)==(1024,512,100000)
    smoke=args('B','--strong','--smoke','--updates','32','--opening-updates','32','--eval-updates','32','--episodes','256')
    assert (smoke.updates,smoke.opening_updates,smoke.eval_updates,smoke.episodes)==(32,32,32,256)


def test_dashboard_labels_new_opponent_and_replay():
    import pytest
    pytest.importorskip('plotly')
    from scripts.monitor_pbs_depth_learning import render_page
    page=render_page(vars(args('B','--strong')))
    assert 'Playing strength against frozen hybrid 152k' in page
    assert 'Win rate versus hybrid 152k (%)' in page
    assert 'Replay is capped at 300,000 positions.' in page
