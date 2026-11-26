import numpy as np
import torch
from scripts.pbs_ragged_reply import RaggedReplyEngine
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_current_half_learning import CurrentHalfEngine
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs18_value_v2 import valid_range


def test_ragged_replies_match_independent_unpadded_solves():
    # Real rank-count game features, reduced legal-claim suffix for a cheap
    # float64 arithmetic gate. This is not a policy-strength test.
    from scripts.pbs55_runtime import game55
    d,t,c=game55('cpu');d,t,c=d.double(),t.double()[:,:,:7],c.double()
    # HalfCallValue assumes its full 69-claim feature construction, so keep the
    # model's original truth and let the test tree restrict legal claims.
    _,full,_=game55('cpu');net=HalfCallValue(d,full.double(),c,width=16).double();net.zero_residual=True
    # The leaf implementation takes payoff slices from net; retain consistency
    # of claim indexing by using an early subgame of the full game instead.
    t=full.double();lasts=[62,64,66]
    gen=torch.Generator().manual_seed(20201120)
    x=valid_range(torch.rand(3,len(d),generator=gen,dtype=torch.float64));y=valid_range(torch.rand(3,len(d),generator=gen,dtype=torch.float64))
    batch=RaggedReplyEngine(d,t,net,lasts,graph=False);actual=batch.root_means(x,y,[1,4,16])
    for row,last in enumerate(lasts):
        tr=SharedMassTree(d,t,last,0,depth=2,shared_calls=True)
        engine=CurrentHalfEngine(tr,net,1,False,graph=False,refresh=4)
        engine.x.copy_(x[row:row+1]);engine.y.copy_(y[row:row+1]);engine.draws.fill_(16);engine.reset()
        for it in range(1,17):
            engine.advance(it)
            if it in actual:
                p=engine.averages[0][0][0];expected=p.new_zeros(246,70);expected[:,0]=p[0];expected[:,last+2:]=p[1:].T
                torch.testing.assert_close(actual[it][row],expected,rtol=1e-8,atol=1e-10)
                assert not bool(actual[it][row,:,1:last+2].any())
    changed=[63,62,65];batch.configure(changed);actual=batch.root_means(x,y,[4])
    for row,last in enumerate(changed):
        independent=RaggedReplyEngine(d,t,net,[last],graph=False)
        expected=independent.root_means(x[row:row+1],y[row:row+1],[4])[4][0]
        torch.testing.assert_close(actual[4][row],expected,rtol=1e-8,atol=1e-10)
