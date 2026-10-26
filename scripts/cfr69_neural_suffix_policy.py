"""Playable M/R prefix plus neural suffix, including fresh D1 probability queries."""
from collections import OrderedDict
import numpy as np
import torch
from liars_poker.serialization import load_policy
from liars_poker.training.frozen_prefix import FrozenMRPrefix, FrozenMPrefix
from scripts.build_cfr69_p2_p1_d1_column import StableGroupOpeningRollout, GPUFeatureFirstReplyBR, OwnedProbCache
from scripts.cfr69_r_policy import RResponder


class SuffixPolicy:
    def __init__(self, suffix, m, r=None, prefix_mode='both'):
        base, self.spec = load_policy(str(suffix))
        self.encoder, self.device = base.encoder, torch.device('cuda')
        self.engine = StableGroupOpeningRollout(str(suffix), 'cuda')
        self.k, self.n = 69,126
        if prefix_mode not in ('both', 'p1'): raise ValueError(prefix_mode)
        self.prefix_mode = prefix_mode
        self.prefix = (FrozenMPrefix(m,self.engine.hand_features) if prefix_mode=='p1'
                       else FrozenMRPrefix(m,r,self.engine.hand_features))
        if prefix_mode=='both':
            self.first = self.prefix.tables[2].cpu().numpy()
        else:
            # The shared D1 prefetcher uses an immutable first-reply table.
            # P2 is neural here: materialize its exact network probabilities,
            # never borrow R06 or depend on a cache entry staying resident.
            with torch.inference_mode():
                history=torch.eye(self.k,device=self.device).repeat_interleave(self.n,dim=0)
                hand=torch.arange(self.n,device=self.device).repeat(self.k)
                last=torch.arange(self.k,device=self.device).repeat_interleave(self.n)
                self.first=self.probs(history,last,hand,1).reshape(self.k,self.n,self.k+1).cpu().numpy()
                self.first_gpu=torch.as_tensor(self.first,device=self.device)
        self.cache = OrderedDict()

    def _model(self, parity): return self.engine.model[parity]

    @torch.inference_mode()
    def probs(self, history, last, hand, depth):
        if self.prefix.is_fixed(depth): return self.prefix.probs_ids(history,hand,depth)
        if self.prefix_mode=='p1' and depth==1 and hasattr(self,'first_gpu'):
            return self.first_gpu[last,hand]
        logits=self._model(depth%2)(torch.cat((self.engine.hand_features[hand],history),1))
        logits[:,1:].masked_fill_(self.engine.claim_indices[None]<=last[:,None],-torch.inf)
        return torch.softmax(logits,1)

    @torch.inference_mode()
    def probabilities_for_hid(self,hid):
        depth=hid.bit_count()
        history=torch.zeros((126,69),device='cuda')
        claims=[i for i in range(69) if hid>>i&1]
        history[:,claims]=1
        return self.probs(history,torch.full((126,),hid.bit_length()-1,device='cuda'),
                          torch.arange(126,device='cuda'),depth).cpu().numpy()


class SuffixBR(RResponder):
    def _probs_uncached(self,hid):
        return self.opponent.probabilities_for_hid(hid)

    def _fetch(self,hids):
        unique=list(dict.fromkeys(hids))
        fixed=[h for h in unique if self.opponent.prefix.is_fixed(h.bit_count())]
        neural=[h for h in unique if not self.opponent.prefix.is_fixed(h.bit_count())]
        # Never pass fixed rows to the neural-only prefetcher: inserting other
        # rows can evict an earlier cached fixed row before that prefetch runs.
        GPUFeatureFirstReplyBR._fetch(self,neural)
        for h in fixed:
            if h not in self._probs:self._probs.put(h,self.opponent.probabilities_for_hid(h))


def responder(policy):
    br=SuffixBR(policy,depth=1,cache_size=32000,max_batch_histories=512)
    br.choice_kernel='native'
    br._probs=OwnedProbCache(br._probs.compute,br._probs.maxsize)
    legal=[br.rules.legal_actions_from_last(None)]+[br.rules.legal_actions_from_last(i) for i in range(69)]
    br._actions=lambda hid:legal[int(hid).bit_length()]
    policy.engine.responder=br
    policy.engine.batch_responder=True
    policy.engine.responder_history_batch_size=32
    return br
