"""Small CPU check of the saved historical opponent's batched probabilities."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs30_evaluation import FrozenOpponent

torch.set_num_threads(1)
p=FrozenOpponent('artifacts/cfr_plus_30_5090/cfr30_5090_lr1e4_fork_0210_20261006/1110m/average_policy',torch.device('cpu'))
assert len(p.hands)==35
with torch.no_grad():
    for hid in (0,1,3,7,15,1<<29):
        history=tuple(i for i in range(30) if hid>>i&1);actor=len(history)%2
        got=p.probabilities([hid],actor)[0]
        legal=([-1] if history else [])+list(range(hid.bit_length(),30))
        cols=p.policy._cols(legal)
        for hand in (0,17,34):
            want=p.policy._legal_probs(pid=actor,hand=p.hands[hand],history=history,legal=legal)
            np.testing.assert_allclose(got[hand,cols],want,atol=1e-6,rtol=1e-5)
print('Historical opponent batched probabilities verified for both seats and terminal-adjacent histories')
