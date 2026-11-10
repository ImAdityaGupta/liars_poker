"""P1 M/mu prefixes plus frozen suffix, against saved P2 opening + own D1."""
import numpy as np
import torch
from liars_poker.eval.gpu_sampled_best_response import TensorD1Evaluator,counter_uniforms
from scripts.cfr69_neural_suffix_policy import SuffixPolicy,responder


class MTensorEvaluator(TensorD1Evaluator):
    METHOD='m_mu_tensor_saved_start_d1_v1'

    def __init__(self,suffix,snapshot,early,*,inference_rows=65536,parent_chunk=128):
        self.target=SuffixPolicy(suffix,snapshot,prefix_mode='p1')
        ref=responder(self.target)
        self.policy=self.target;self.device=torch.device('cuda')
        self.k,self.rules=ref.k,ref.rules
        assert self.k==69 and len(ref.hands)==126
        self.inference_rows,self.parent_chunk=inference_rows,parent_chunk
        self.indices=torch.arange(self.k,device=self.device)
        self.hands=[self.target.engine.hand_features]*2
        self.blockers=[torch.as_tensor(ref.blockers,device=self.device)]*2
        self.hand_cdf=[torch.as_tensor(np.cumsum(ref.hand_weights/ref.hand_weights.sum()),device=self.device)]*2
        truth=torch.as_tensor(np.stack(ref.truth,axis=-1),device=self.device,dtype=torch.float64)
        self.truth=[truth,truth.transpose(0,1)]
        self.legal=torch.zeros((70,70),device=self.device,dtype=torch.bool)
        for last in range(-1,self.k):
            self.legal[last+1,[int(a)+1 for a in self.rules.legal_actions_from_last(None if last<0 else last)]]=True
        choices=np.load(early)
        assert choices.shape==(69,126) and np.all(choices==choices.astype(np.int64))
        for claim,row in enumerate(choices):
            assert np.all((row==-1)|((row>claim)&(row<69)))
        self.early=torch.as_tensor(choices.astype(np.int64),device=self.device)
        self.network_rows=0;self.choice_cache={};self.cache_choices=True

    @torch.inference_mode()
    def probabilities(self,histories,actor):
        if actor!=0:raise ValueError('Only P1 target probabilities are supported')
        n=126;outputs=[]
        for chunk in histories.split(max(1,self.inference_rows//n)):
            counts=chunk.sum(1).long()
            result=torch.empty((len(chunk),n,70),device=self.device)
            for depth in (0,2,4):
                mask=counts==depth if depth<4 else counts>=4
                ids=mask.nonzero().flatten()
                if not len(ids):continue
                h=chunk[ids,None].expand(-1,n,-1).reshape(-1,69)
                hands=torch.arange(n,device=self.device).repeat(len(ids))
                result[ids]=self.target.probs(h,self.last(h),hands,depth).reshape(len(ids),n,70)
                if depth>=4:self.network_rows+=len(h)
            assert torch.all(counts%2==0)
            outputs.append(result)
        return torch.cat(outputs)

    def choose_actions(self,histories,hands,belief,seat,decision):
        if seat!=1:raise ValueError('Only P2 attacking P1 is supported')
        if self.early is not None and decision==1:return self.early[self.last(histories),hands]+1
        if not self.cache_choices:return super().choose_actions(histories,hands,belief,seat,decision)
        packed=np.packbits(histories.to(torch.uint8).cpu().numpy(),axis=1,bitorder='little')
        keys=np.ascontiguousarray(np.c_[packed,hands.cpu().numpy().astype(np.uint8)]).view('V10').ravel()
        unique,first,inverse=np.unique(keys,return_index=True,return_inverse=True)
        actions=np.array([self.choice_cache.get(k.tobytes(),-1) for k in unique],dtype=np.int64)
        missing=np.flatnonzero(actions<0)
        if len(missing):
            rows=torch.as_tensor(first[missing],device=self.device)
            chosen=super().choose_actions(histories[rows],hands[rows],belief[rows],seat,decision).cpu().numpy()
            actions[missing]=chosen
            for i,a in zip(missing,chosen):self.choice_cache[unique[i].tobytes()]=int(a)
        return torch.as_tensor(actions[inverse],device=self.device)

    def score(self,games,*,seed=202610289,start=0,batch=65536):
        result=np.empty(games,np.float64)
        for offset in range(0,games,batch):
            count=min(batch,games-offset)
            draws=counter_uniforms(seed,start+offset,count,71,1)
            hands=torch.searchsorted(self.hand_cdf[1],torch.as_tensor(draws[:,0].copy(),device=self.device)).clamp_max(125)
            result[offset:offset+count]=1-self.play_draws(hands,draws[:,1:],1)
        return result


def validate(gpu):
    from scripts.benchmark_cfr69_r_tensor_eval import score_trajectory
    ref=responder(gpu.target)
    early=gpu.early.cpu().numpy()
    def choice(hid,hand,seat):
        if hid.bit_count()==1:return int(early[hid.bit_length()-1,hand])
        return int(ref.depth_one_choices_many([hid],[hand],seat)[0])
    ref._choice=choice
    draws=counter_uniforms(8271,0,128,71,1)
    hands=np.searchsorted(gpu.hand_cdf[1].cpu().numpy(),draws[:,0])
    actual=gpu.play_draws(hands,draws[:,1:],1)
    expected=np.array([score_trajectory(ref,int(h),1,u) for h,u in zip(hands,draws[:,1:])])
    np.testing.assert_allclose(actual,expected,atol=2e-6,rtol=0)
    rng=np.random.default_rng(982);prob_error=0.
    for depth in (0,2,4,8):
        claims=[np.sort(rng.choice(69,depth,replace=False)) for _ in range(8)]
        history=torch.zeros((8,69),device='cuda')
        for i,c in enumerate(claims):history[i,c]=1
        hids=[sum(1<<int(c) for c in row) for row in claims]
        ref._fetch(hids)
        p=gpu.probabilities(history,0).cpu().numpy();q=np.stack([ref._probs(h) for h in hids])
        np.testing.assert_allclose(p,q,atol=2e-6,rtol=1e-5)
        prob_error=max(prob_error,float(np.max(np.abs(p-q))))
    gpu.cache_choices=False;x=gpu.score(1024,seed=92,batch=512)
    gpu.cache_choices=True;y=gpu.score(1024,seed=92,batch=1024)
    np.testing.assert_allclose(x,y,atol=2e-6,rtol=0)
    return dict(trajectories=128,max_score_error=float(np.max(np.abs(actual-expected))),
                max_probability_error=prob_error,cache_batch_error=float(np.max(np.abs(x-y))))
