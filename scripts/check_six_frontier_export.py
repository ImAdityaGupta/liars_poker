"""Small exact check of policy-only publication, independent of production."""
from types import SimpleNamespace
import time,json
import torch
from scripts.pbs_six_frontier_study import OUT,atomic
from scripts.check_pbs_checkpoint_cycle import setup,expansions,state,compare
from scripts.pbs_direct_checkpoint import DirectCheckpoint
from scripts.pbs_checkpoint_policy import CheckpointOpening
from scripts.export_six_frontier_policy import export

@torch.no_grad()
def main():
    args=SimpleNamespace(full=False);s=setup(args);s.grow(expansions(s,args));s.advance(3)
    s.start_online_average(chunk=4096,max_gib=1);s.advance(3)
    folder=OUT/f'export_check_{time.time_ns()}';folder.mkdir(parents=True)
    env=folder/'environment.pt';torch.save(dict(d=s.d.cpu(),truth=s.truth.cpu(),experts=s.net.experts.cpu()),env)
    s.frozen_environment=env;s.checkpoint_growth=[dict(iteration=0,expansions=expansions(s,args))]
    before=state(s,False)
    full=DirectCheckpoint(folder/'restart',identity={'check':'export'})
    full.start(s,asynchronous=False)
    receipt=export(s,folder/'policy',{'check':'export'})
    assert compare(state(s,False),before)==0
    a=CheckpointOpening.load(full.latest()[0]);b=CheckpointOpening.load(folder/'policy');count=0
    for history in range(1<<s.truth.shape[-1]):
        if a.covers(history):
            torch.testing.assert_close(a.rows(history),b.rows(history),rtol=0,atol=0);count+=1
    for seat,history in ((0,31),(1,63)):
        sa=a.summary(history,seat,'cpu');sb=b.summary(history,seat,'cpu')
        torch.testing.assert_close(sa.own,sb.own,rtol=0,atol=0)
        torch.testing.assert_close(sa.opponent_value,sb.opponent_value,rtol=0,atol=0)
    assert b.manifest['version']=='online_policy_v1'
    atomic(OUT/'export_check.json',dict(passed=True,source_unchanged=True,rows_identical=count,receipt=receipt))
    print(json.dumps(dict(passed=True,rows_identical=count,source_unchanged=True)))

if __name__=='__main__':main()
