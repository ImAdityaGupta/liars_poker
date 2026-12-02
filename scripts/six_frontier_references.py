"""Frozen requested opponents for exact-prefix scoring, when assets are present."""
from pathlib import Path
import hashlib,json
import torch
from scripts.pbs_six_frontier_study import ROOT,OUT,event

class NeuralBlock:
    def __init__(self,policy,seat):self.policy,self.seat=policy,seat
    def covers(self,history):return history.bit_count()%2==self.seat
    def rows(self,history):return self.rows_many([history])[0]
    def rows_many(self,histories):return self.policy.tensor_probabilities(histories,self.seat)

class NeuralPolicy:
    def __init__(self,policy,seat):self.policy=policy;self.opening=NeuralBlock(policy,seat)
    def tensor_probabilities(self,histories,actor):return self.policy.tensor_probabilities(histories,actor)

def identity(folder):
    result=[]
    for p in sorted(Path(folder).rglob('*')):
        if not p.is_file():continue
        h=hashlib.sha256()
        with p.open('rb') as f:
            while b:=f.read(8*2**20):h.update(b)
        result.append([str(p.relative_to(folder)),p.stat().st_size,h.hexdigest()])
    if not result:raise FileNotFoundError(f'Frozen reference assets unavailable: {folder}')
    return result

def load(panel,d,t):
    if panel in ('G0','G50','G100'):return load_gadget(panel,d,t)
    if panel=='H152':
        from scripts.pbs55_runtime import Opponent55
        folder=ROOT/'artifacts/reference_hybrid152k/average_policy'
        ident=dict(tag=panel,files=identity(folder))
        policy=Opponent55(folder,device=d.device)
        return [NeuralPolicy(policy,s) for s in (0,1)],ident,5
    if panel!='2x2_50':raise ValueError(panel)
    from scripts.pbs_match_policies import lazy_plan
    from scripts.pbs_final_engine import FinalSearch
    from scripts.pbs_regularized_gadget import RegularizedPolicy,RegularizedBlock
    from scripts.pbs_sog_committed import save_plan
    from scripts.pbs_continuation_game_engine import ContinuationGameBank
    base=ROOT/'artifacts/pbs_sog_learning_lab_20261121/continuation_games_20261126'
    folder=base/'final/opening';model=base/'fit512/game/model.pt'
    ident=dict(tag=panel,files=identity(folder),matrix=identity(model.parent))
    plan=lazy_plan(folder,lambda **v:event(**v))
    bank=torch.load(model,map_location=d.device,weights_only=False)
    net=ContinuationGameBank(d,t,bank['experts']);net.requires_grad_(False)
    search=FinalSearch(d,t,net,alpha=.5,updates=1024,extra_edges=65536,passes=4,selection_updates=16,
        max_depth=8,terminal_cutoff=10,progress=lambda v:event(stage='later_search',policy=panel,**v))
    fingerprint=hashlib.sha256(json.dumps(ident,sort_keys=True).encode()).hexdigest()[:16]
    class CachedReference(RegularizedPolicy):
        @torch.no_grad()
        def block(self,history):
            if self.opening.covers(history):return self.opening
            anchor=history^(1<<(history.bit_length()-1))
            folder=OUT/f'plan_cache/reference_{panel}_{fingerprint}/p{self.seat}/{anchor}'
            if anchor not in self.blocks and (folder/'complete.json').exists():
                assert json.loads((folder/'complete.json').read_text())['identity']==ident
                self.blocks[anchor]=RegularizedBlock(lazy_plan(folder,lambda **v:None),self.seat)
            before=self.solves;result=super().block(history)
            if self.solves>before and result.plan.history==anchor and not (folder/'complete.json').exists():
                save_plan(folder,result.plan,ident)
            return result
    return [CachedReference(search,s,plan.block(s),max_blocks=16) for s in (0,1)],ident,6


def load_g0(d,t):
    return load_gadget('G0',d,t)


def load_gadget(panel,d,t):
    """The historical frozen G0: single refitted M, original saved opening.

    Keep the exact November recipe, including its terminal cutoff and growth.
    It is not the newer 2x2 policy with its alpha changed.
    """
    from scripts.pbs_match_policies import lazy_plan,sha
    from scripts import run_pbs_five_search as base
    from scripts.pbs_regularized_gadget import RegularizedSearch,RegularizedPolicy,RegularizedBlock
    from scripts.pbs_sog_committed import save_plan
    from scripts.pbs_sog_committed import CommittedPolicy,CommittedBlock
    from scripts.pbs_large_search import LargeChoiceSearch
    assert panel in ('G0','G50','G100')
    alpha={'G0':0.,'G50':.5,'G100':1.}[panel]
    folder=ROOT/'artifacts/pbs_sog_learning_lab_20261121/matrix_refit_20261125'
    opening=folder/'refit/opening_4096';matrix=folder/'refitted_M.pt'
    receipt=__import__('json').loads((opening/'complete.json').read_text())
    assert receipt['identity']['matrix_sha256']==sha(matrix)
    ident=dict(tag=panel,files=identity(opening),matrix_sha256=sha(matrix),
        recipe=dict(alpha=alpha,updates=1024,extra_edges=65536,passes=4,selection_updates=16,
                    max_depth=8,terminal_cutoff=10,execution='commit to frontier'))
    prior=base.SOURCE
    try:
        base.SOURCE=matrix;gd,gt,_,net=base.setup()
    finally:base.SOURCE=prior
    torch.testing.assert_close(gd,d,rtol=0,atol=0);torch.testing.assert_close(gt,t,rtol=0,atol=0)
    torch.set_num_threads(4)
    plan=lazy_plan(opening,lambda **v:event(**v))
    opts={} if panel=='G100' else dict(alpha=alpha)
    search_type=LargeChoiceSearch if panel=='G100' else RegularizedSearch
    policy_type=CommittedPolicy if panel=='G100' else RegularizedPolicy
    block_type=CommittedBlock if panel=='G100' else RegularizedBlock
    search=search_type(d,t,net,**opts,updates=1024,extra_edges=65536,
        passes=4,selection_updates=16,max_depth=8,terminal_cutoff=10,
        progress=lambda v:event(stage='later_search',policy=panel,**v))
    fingerprint=hashlib.sha256(json.dumps(ident,sort_keys=True).encode()).hexdigest()[:16]
    class CachedG0(policy_type):
        @torch.no_grad()
        def block(self,history):
            if self.opening.covers(history):return self.opening
            anchor=history^(1<<(history.bit_length()-1))
            cache=OUT/f'plan_cache/reference_{panel}_{fingerprint}/p{self.seat}/{anchor}'
            if anchor not in self.blocks and (cache/'complete.json').exists():
                assert json.loads((cache/'complete.json').read_text())['identity']==ident
                self.blocks[anchor]=block_type(lazy_plan(cache,lambda **v:None),self.seat)
            before=self.solves;result=super().block(history)
            if self.solves>before and result.plan.history==anchor and not (cache/'complete.json').exists():
                save_plan(cache,result.plan,ident)
            return result
    return [CachedG0(search,s,plan.block(s),max_blocks=32) for s in (0,1)],ident,{'G0':7,'G50':8,'G100':9}[panel]
