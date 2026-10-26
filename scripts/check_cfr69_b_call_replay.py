"""69-claim replay checks for the B/CALL cut-menu handoff."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.cfr69_r_policy import RPolicy
from scripts.evaluate_cfr69_r import play
from scripts.benchmark_cfr69_opening_rollouts import deal_distribution

torch.set_num_threads(1)
root=Path('artifacts/cfr69_r_meta_20261024/evaluation_b/optimized_early_b_call')
p=RPolicy('artifacts/cfr69_opening_rollout_bench_20261020/base_policy',
          'artifacts/cfr69_r_checks_20261024/b_equivalent',group_kernel='native')
pairs,weights=deal_distribution(p.spec,p.engine.hands)
rng=np.random.default_rng(11737);deals=pairs[rng.choice(len(pairs),4096,p=weights)];h0,h1=deals.T
draw=rng.random((len(deals),70),dtype=np.float32)
# Force early low raises, exercising the cut rather than relying on random coverage.
opening=torch.zeros(126,device='cuda',dtype=torch.long)
response=torch.full((69,69,126),-1,device='cuda',dtype=torch.long)
for r in range(68):response[:,r]=r+1
early=dict(opening=opening,response=response)
base=play(p,'test',h0,h1,draw,early=early)
early['quad_base']=torch.as_tensor(np.r_[0,np.cumsum(p.widths-1)][:-1],device='cuda')
early['call_menu']=torch.zeros((864501,16),device='cuda',dtype=torch.uint8)
same=play(p,'test',h0,h1,draw,early=early)
np.testing.assert_array_equal(base,same)
early['call_menu'].fill_(255)
called=play(p,'test',h0,h1,draw,early=early)
del early['call_menu']
original=p.engine._response_actions
p.engine._response_actions=lambda history,last,hand,depth,seat:torch.full_like(hand,-1)
reference=play(p,'test',h0,h1,draw,early=early,br=True)
np.testing.assert_array_equal(called,reference)
changed=int(np.count_nonzero(abs(called-base)>1e-6))
assert changed>0,'No sampled games exercised the different continuation'
result=dict(games=len(deals),all_B_bitwise_equal=True,all_CALL_bitwise_equal=True,
            games_changed_by_CALL=changed)
(root/'replay_checks.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
