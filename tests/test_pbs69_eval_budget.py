from scripts.pbs69_eval_budget import precision_count,plan_evaluation,final_count,reserve_final,midpoint_plan,continuous_plan


def test_precision_count_and_credit_defer_instead_of_discarding_samples():
    assert precision_count([.06891677,.04917566])==2688
    p=plan_evaluation(3600,0,[.01,.008],1.)
    assert p['ready'] and p['games_per_seat']==512
    p=plan_evaluation(3600,800,[.01,.008],1.)
    assert not p['ready'] and p['games_per_seat']==512


def test_final_comparisons_share_allowance_and_preserve_twenty_percent_ceiling():
    p=plan_evaluation(28800,3600,[.02,.01],2.,final=True,remaining_comparisons=3)
    assert p['available_seconds']==1200 and not p['ready']
    assert final_count(1024,7200,2.,3)==896
    assert final_count(1024,100,2.,3)==0


def test_final_reservation_uses_unspent_progress_credit_without_exceeding_fraction():
    f=reserve_final(2000,0,28000,7000,7200)
    assert f==6000
    assert f/(2000+28000)==.2
    assert reserve_final(2000,1000,27000,7000,7200)==5000


def test_midpoint_uses_fixed_count_and_is_not_blocked_by_old_progress_cap():
    rate=1596.69573728/1024
    p=midpoint_plan(10800,0,rate,18000,36000,False)
    assert p['ready'] and p['games_per_seat']==1024
    assert p['estimated_seconds']>1800  # Previously this made progress impossible.
    assert not midpoint_plan(10800,0,rate,17999,36000,False)['ready']
    assert not midpoint_plan(10800,1600,rate,22000,36000,True)['ready']
    assert not midpoint_plan(3600,0,rate,18000,36000,False)['ready']


def test_continuous_rotation_is_restart_safe_and_has_no_lifetime_budget_cap():
    rate=1596.69573728/1024
    p=continuous_plan(10800,0,[],rate,18000,18000)
    assert p['ready'] and p['opponent']=='B' and p['games_per_seat']==1024
    assert not continuous_plan(10800,0,[],rate,17999,18000)['ready']
    done=[]
    for i,tag in enumerate(('B','J','best')):
        done.append(dict(label=tag+'_precision_rolling',opponent=tag,training_seconds=10800*(i+1),
            pooled_job_seconds=1600,requested_games_per_seat=1024 if i==0 else 1280))
        p=continuous_plan(10800*(i+2),1600*(i+1),done,rate,1000000,18000)
        assert p['ready'] and p['opponent']==('J','best','B')[i] and p['games_per_seat']==1280
    assert not continuous_plan(done[-1]['training_seconds']+60,4800,done,rate,1000000,18000)['ready']
    assert continuous_plan(360000,72000,done,rate,1000000,18000)['ready']


def test_continuous_recognizes_an_existing_midpoint_and_waits_for_earned_credit():
    done=[dict(label='B_precision_midpoint',opponent='B',training_seconds=10000,
               pooled_job_seconds=1600,requested_games_per_seat=1024)]
    p=continuous_plan(18000,4000,done,2.,100000,18000)
    assert p['opponent']=='J' and not p['ready']
