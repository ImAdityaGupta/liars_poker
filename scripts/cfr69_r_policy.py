"""Frozen R policy: two tabular P2 decisions, followed by B everywhere else."""
from itertools import combinations
import json
from pathlib import Path
import numpy as np
import torch
from scripts.build_cfr69_p2_p1_d1_column import FirstReplyBPolicy, GPUFeatureFirstReplyBR, OwnedProbCache


class RPolicy(FirstReplyBPolicy):
    def __init__(self, blueprint, snapshot, **kwargs):
        snapshot = Path(snapshot)
        info = json.loads((snapshot/'complete.json').read_text())
        if info.get('benchmark_only') or info.get('format') != 'p2-first-and-packed-second-v1':
            raise ValueError('Not a playable R policy')
        if info.get('suffix_policy') and Path(info['suffix_policy']).resolve()!=Path(blueprint).resolve():
            raise ValueError('This policy requires its recorded frozen suffix')
        super().__init__(Path(blueprint), snapshot, **kwargs)
        triples = np.asarray(list(combinations(range(self.k),3)),np.int64)
        self.triples = triples
        self.widths = self.k-triples[:,-1]
        self.offsets = np.r_[0,np.cumsum(self.widths*self.n)]
        self.second = np.load(snapshot/'p2_second_packed.npy',mmap_mode='r')
        if self.second.shape != (self.offsets[-1],): raise ValueError('Wrong second table size')
        self.triple_index = {sum(1<<int(c) for c in t):i for i,t in enumerate(triples)}
        self.lookup3 = torch.full((self.k,self.k,self.k),-1,device='cuda',dtype=torch.long)
        self.lookup3[tuple(torch.as_tensor(triples.T,device='cuda'))] = torch.arange(len(triples),device='cuda')
        self.first_gpu = torch.as_tensor(np.array(self.first),device='cuda')
        self.second_gpu = None  # Column workers only need small CPU rows.

    def second_row(self,hid):
        i = self.triple_index[int(hid)]
        width = self.widths[i]
        packed = self.second[self.offsets[i]:self.offsets[i+1]].reshape(self.n,width)
        row = np.zeros((self.n,self.k+1),np.float32)
        row[:,0] = packed[:,0]
        row[:,self.triples[i,-1]+2:] = packed[:,1:]
        return row

    def prefetch(self,hids):
        for hid in dict.fromkeys(map(int,hids)):
            if hid.bit_count()==3 and hid not in self.cache:
                self.cache[hid] = self.second_row(hid)
        super().prefetch(hids)

    @torch.inference_mode()
    def probs(self,history,last,hand,depth):
        if depth==1: return self.first_gpu[last,hand]
        if depth==3:
            if self.second_gpu is None:
                self.second_gpu=torch.as_tensor(np.array(self.second),device='cuda')
                self.offset_gpu=torch.as_tensor(self.offsets[:-1],device='cuda')
                self.width_gpu=torch.as_tensor(self.widths,device='cuda')
            claims=torch.nonzero(history,as_tuple=True)[1].reshape(-1,3)
            p=self.lookup3[claims[:,0],claims[:,1],claims[:,2]]
            width=self.width_gpu[p]
            positions=torch.arange(self.k+1,device='cuda')[None]
            valid=positions<width[:,None]
            idx=self.offset_gpu[p,None]+hand[:,None]*width[:,None]+torch.where(valid,positions,0)
            packed=self.second_gpu[idx]*valid
            result=torch.zeros_like(packed)
            result[:,0]=packed[:,0]
            rr,cc=torch.nonzero(valid[:,1:],as_tuple=True)
            result[rr,last[rr]+2+cc]=packed[rr,cc+1]
            return result
        engine=self.engine
        logits=engine.model[1](torch.cat((engine.hand_features[hand],history),1))
        logits[:,1:].masked_fill_(engine.claim_indices[None]<=last[:,None],-torch.inf)
        return torch.softmax(logits,1)


class RResponder(GPUFeatureFirstReplyBR):
    def _depth_one_choices_for_hands(self,hid,hands,seat):
        # Scores are unnormalized win probabilities. Float32 policy rows can
        # otherwise make a raise score slightly more than a certain CALL win.
        # Enforce the exact probability bounds before deterministic argmax.
        import time
        start=time.perf_counter()
        actions,values=self._native_values(hid,np.asarray(hands),seat)
        mass=self.blockers[np.asarray(hands)]@self._reach(hid,seat)
        values=np.minimum(np.maximum(values,0.),mass[:,None])
        # Only double-precision summation ties, not a strategic action margin.
        best=values.max(1,keepdims=True)
        tied=values>=best-np.maximum(mass[:,None],1e-300)*1e-12
        result=np.asarray(actions,dtype=np.int16)[tied.argmax(1)]
        self.choice_score_s=getattr(self,'choice_score_s',0.)+time.perf_counter()-start
        return result

    def _fetch(self,hids):
        for hid in dict.fromkeys(map(int,hids)):
            if hid.bit_count()==3 and hid not in self._probs:
                self._probs.put(hid,self.opponent.second_row(hid))
        super()._fetch(hids)


def make_responder(policy):
    br=RResponder(policy,depth=1,cache_size=32000,max_batch_histories=512)
    br.choice_kernel='native'
    br._probs=OwnedProbCache(br._probs.compute,br._probs.maxsize)
    legal=[br.rules.legal_actions_from_last(None)]+[br.rules.legal_actions_from_last(i) for i in range(br.k)]
    br._actions=lambda hid:legal[int(hid).bit_length()]
    engine=policy.engine
    engine.responder=br
    engine.batch_responder=True
    engine.responder_history_batch_size=32
    return br
