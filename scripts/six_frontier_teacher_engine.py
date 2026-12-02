"""Use the production three-term TF32 kernels in the small batched teacher."""
import torch
from scripts.pbs_continuation_game_engine import ContinuationGameEngine,_game_inputs,_game_outputs,tr
from scripts.pbs_game_matmul import game_bmm

class TensorTeacher(ContinuationGameEngine):
    def _fused_leaves(self,reaches,seat,value):
        count,h,actor=len(self.tree.boundary),len(self.d),self.tree.actor
        if self.response_workspace is None:
            rows=min(self.leaf_rows,max(len(ids) for ids,_,_ in self.choice_leaf.groups))
            self.response_workspace=[self.d.new_empty(5*rows*h) for _ in range(2)]
        for group,(ids,_,_) in enumerate(self.choice_leaf.groups):
            for begin in range(0,len(ids),self.leaf_rows):
                ii=ids[begin:begin+self.leaf_rows];n=len(ii)
                inp=self.response_workspace[0][:5*n*h].view(5,n,h);q=self.response_workspace[1][:5*n*h].view(5,n,h)
                _game_inputs[(tr.cdiv(n*h,256),)](reaches[actor],reaches[1-actor],self.choice_reg,self.choice_sum,
                    self.response_reg,self.response_sum,ii,self.tree.boundary,self.counter,inp,count,self.tree.n,h,n,
                    seat==actor,seat==0,256,enable_fp_fusion=False)
                game_bmm(inp,self.response_packed[group][0 if seat==actor else 1],q)
                _game_outputs[(tr.cdiv(n*h,256),)](q,self.choice_reg if seat==actor else self.response_reg,
                    ii,self.tree.boundary,value,count,self.tree.n,h,n,seat==actor,torch.finfo(self.d.dtype).eps,256,
                    enable_fp_fusion=False)
