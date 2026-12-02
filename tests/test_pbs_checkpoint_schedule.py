from types import SimpleNamespace
import pytest
from scripts.pbs_checkpoint_schedule import CheckpointSchedule


def test_elapsed_time_not_iteration_rate_and_fail_closed():
    now=[0.];calls=[]
    def save(stream,writer,asynchronous):
        assert asynchronous is False
        calls.append(stream.iteration);now[0]+=200
        return {'iteration':stream.iteration}
    cp=SimpleNamespace(start=save)
    schedule=CheckpointSchedule(cp,clock=lambda:now[0])
    stream=SimpleNamespace(iteration=1)
    assert schedule.save(stream,None) is None
    stream.iteration=2;schedule.save(stream,None)
    assert calls==[2] and schedule.deadline==3000
    now[0]=2999;stream.iteration=99
    assert not schedule.due(99)
    now[0]=3000;schedule.save(stream,None)
    assert calls==[2,99] and schedule.deadline==6000
    schedule.restored(99);assert not schedule.due(99)
    now[0]+=3000;stream.iteration=100
    def fail(*a,**kw):raise OSError('full disk')
    cp.start=fail
    with pytest.raises(OSError):schedule.save(stream,None)
    assert schedule.last_iteration==99  # failure never advances the protection point
