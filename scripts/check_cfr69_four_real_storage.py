"""Round-trip real 69-claim pilot values, including both 64-bit hand masks."""
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.cfr69_four_storage import ColumnWriter,FourValueStore
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout

root=Path('artifacts/cfr69_q_four_solver_20261024/real_storage_check')
pilot=Path('artifacts/cfr69_q_four_claim_pilot_20261024/long_8_128')
engine=BatchedOpeningRollout('artifacts/cfr69_opening_rollout_bench_20261020/base_policy','cuda')
truth=engine.truth.cpu().numpy()
pairs=np.load('artifacts/cfr69_nested_meta_20261021/leaf_table_bj_16/hand_pairs.npy')
indices=np.load(pilot/'indices.npy')
roots=np.load(pilot/'panel.npy')
values=np.load(pilot/'values.npy',mmap_mode='r')
actions=np.load(pilot/'first_actions.npy')
choose=np.linspace(0,len(indices)-1,64,dtype=int)
writer=ColumnWriter(root/'column',pairs,69,126,'responder',{'real_pilot':str(pilot)})
for lo in range(0,len(choose),16):
    rows=choose[lo:lo+16]
    call=np.where(truth[roots[rows,-1,None],pairs[:,0],pairs[:,1]],-1.,1.)
    writer.write(f'b_{lo}',indices[rows],values[rows],first_actions=actions[rows],call_values=call)
writer.finish(allow_partial=True)
last=np.asarray(list(combinations(range(69),4)),np.uint8)[:,-1]
store=FourValueStore(69,126,pairs,truth,last,'artifacts/cfr69_four_store.so',threads=20)
try: store.load(root/'column')
except ValueError: pass
else: raise AssertionError('Partial column accepted as complete')
store.load(root/'column',allow_partial=True)
p=torch.as_tensor(indices[choose],device='cuda').repeat_interleave(len(pairs))
h=torch.arange(len(pairs),device='cuda').repeat(len(choose))
got=store.lookup(p,h,torch.full_like(p,3)).cpu().numpy().reshape(len(choose),len(pairs))
np.testing.assert_array_equal(got,values[choose].astype(np.float32))
payload=dict(entries=int(got.size),bitwise_equal=True,partial_training_rejected=True,
             raising_hands_low_word=int((actions[choose,:64]>=0).sum()),
             raising_hands_high_word=int((actions[choose,64:]>=0).sum()))
(root/'metrics.json').write_text(json.dumps(payload,indent=2))
print(json.dumps(payload))
