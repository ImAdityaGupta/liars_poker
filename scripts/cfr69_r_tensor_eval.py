"""Showdown tensor D1 evaluation for R/rho tables plus a frozen neural suffix."""
from pathlib import Path
import numpy as np
import torch
from liars_poker.serialization import load_policy
from liars_poker.eval.gpu_sampled_best_response import TensorD1Evaluator,counter_uniforms
from scripts.cfr69_r_policy import RPolicy,make_responder

class RTensorEvaluator(TensorD1Evaluator):
    METHOD='rho_tensor_d1_call_v1'
    def __init__(self,suffix,snapshot,*,early=None,inference_rows=65536,parent_chunk=128):
        self.target=RPolicy(str(suffix),str(snapshot),group_kernel='native')
        reference=make_responder(self.target)
        self.device=torch.device('cuda');self.policy=self.target
        self.k,self.rules=reference.k,reference.rules
        self.inference_rows,self.parent_chunk=inference_rows,parent_chunk
        self.indices=torch.arange(self.k,device=self.device)
        self.hands=[self.target.engine.hand_features]*2
        self.blockers=[torch.as_tensor(reference.blockers,device=self.device)]*2
        weights=reference.hand_weights
        self.hand_cdf=[torch.as_tensor(np.cumsum(weights/weights.sum()),device=self.device)]*2
        self.truth=[torch.as_tensor(np.stack(reference.truth,axis=-1),device=self.device,dtype=torch.float64)]*2
        self.legal=torch.zeros((self.k+1,self.k+1),device=self.device,dtype=torch.bool)
        for last in range(-1,self.k):
            self.legal[last+1,[int(a)+1 for a in self.rules.legal_actions_from_last(None if last<0 else last)]]=True
        self.network_rows=0
        self.choice_cache={}
        self.choice_cache_hits=0
        self.choice_cache_misses=0
        self.cache_choices=True
        self.early=None
        if early:
            with np.load(early) as data:
                self.early={k:torch.as_tensor(data[k].astype(np.int64),device=self.device) for k in ('opening','response')}

    @torch.inference_mode()
    def probabilities(self,histories,actor):
        if actor!=1:raise ValueError('R/rho target evaluation supports only a P1 attacker')
        n=len(self.hands[1]);outputs=[]
        for chunk in histories.split(max(1,self.inference_rows//n)):
            counts=chunk.sum(1).long()
            result=torch.empty((len(chunk),n,self.k+1),device=self.device)
            for depth in (1,3):
                ids=(counts==depth).nonzero().flatten()
                if len(ids):
                    h=chunk[ids,None].expand(-1,n,-1).reshape(-1,self.k)
                    hands=torch.arange(n,device=self.device).repeat(len(ids))
                    result[ids]=self.target.probs(h,self.last(h),hands,depth).reshape(len(ids),n,-1)
            ids=((counts!=1)&(counts!=3)).nonzero().flatten()
            if len(ids):
                h=chunk[ids,None].expand(-1,n,-1).reshape(-1,self.k)
                hands=torch.arange(n,device=self.device).repeat(len(ids))
                result[ids]=self.target.probs(h,self.last(h),hands,5).reshape(len(ids),n,-1)
                self.network_rows+=len(h)
            outputs.append(result)
        return torch.cat(outputs)

    def choose_actions(self,histories,hands,belief,seat,decision):
        if seat!=0:raise ValueError('Only P1 attacking P2 is defined')
        if self.early is not None and decision==0:return self.early['opening'][hands]+1
        if self.early is not None and decision==2:
            claims=histories.nonzero(as_tuple=True)[1].reshape(-1,2)
            return self.early['response'][claims[:,0],claims[:,1],hands]+1
        if not self.cache_choices:
            return super().choose_actions(histories,hands,belief,seat,decision)
        # For a fixed target, a public history and our hand uniquely determine
        # the posterior and D1 action. Reuse these exact decisions across games.
        packed=np.packbits(histories.to(torch.uint8).cpu().numpy(),axis=1,bitorder='little')
        private=hands.cpu().numpy().astype(np.uint8)
        keys=np.ascontiguousarray(np.c_[packed,private]).view('V10').ravel()
        unique,first,inverse=np.unique(keys,return_index=True,return_inverse=True)
        actions=np.array([self.choice_cache.get(k.tobytes(),-1) for k in unique],dtype=np.int64)
        missing=np.flatnonzero(actions<0)
        self.choice_cache_hits+=len(keys)-len(missing)
        self.choice_cache_misses+=len(missing)
        if len(missing):
            rows=torch.as_tensor(first[missing],device=self.device)
            selected=super().choose_actions(histories[rows],hands[rows],belief[rows],seat,decision).cpu().numpy()
            actions[missing]=selected
            for i,a in zip(missing,selected):self.choice_cache[unique[i].tobytes()]=int(a)
        return torch.as_tensor(actions[inverse],device=self.device)

    def score(self,games,*,seed=202610289,start=0,batch=8192):
        result=np.empty(games,np.float64)
        for offset in range(0,games,batch):
            count=min(batch,games-offset)
            draws=counter_uniforms(seed,start+offset,count,self.k+2,0)
            hands=torch.searchsorted(self.hand_cdf[0],torch.as_tensor(draws[:,0].copy(),device=self.device)).clamp_max(len(self.hands[0])-1)
            result[offset:offset+count]=1-self.play_draws(hands,draws[:,1:],0)
        return result
