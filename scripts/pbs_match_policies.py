"""Verified frozen policy definitions; lazy handoff-bound loading."""
import hashlib
import json
from pathlib import Path
import subprocess
import time
import numpy as np
import torch
from scripts.control_pbs_frozen_matrix import ROOT,LAB,OUT
from scripts.pbs_sog_committed import CommittedPlan,CommittedPolicy
from scripts.pbs_sog_fast_choice import FastExplicitChoiceSearch
from scripts.pbs_large_search import LargeChoiceSearch
from scripts.pbs_regularized_gadget import RegularizedSearch,RegularizedPolicy

REFIT=LAB/'matrix_refit_20261125'
FIVE=LAB/'five_search_20261124'
ORIGINAL_M=LAB/'matrix_fit_review_20261122/projected_payoff.pt'
SPEC={
    'C2':dict(opening=FIVE/'openings/opening4ply',matrix=ORIGINAL_M,updates=512,extra=4096),
    'C4':dict(opening=FIVE/'openings/opening4ply_plus1m',matrix=ORIGINAL_M,updates=512,extra=4096),
    'G100':dict(opening=REFIT/'refit/opening_4096',matrix=REFIT/'refitted_M.pt',updates=1024,extra=65536),
    'G50':dict(opening=REFIT/'refit/opening_4096',matrix=REFIT/'refitted_M.pt',updates=1024,extra=65536),
}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*2**20),b''):h.update(chunk)
    return h.hexdigest()


class LazyArrays:
    def __init__(self,folder,receipt,name,log):
        self.folder,self.receipt,self.name,self.log=folder,receipt,name,log
        self.cache={}

    def __getitem__(self,seat):
        if seat in self.cache:return self.cache[seat]
        key=f'{self.name}{seat}';spec=self.receipt['arrays'][key];started=time.perf_counter()
        self.log(stage='loading_policy_array',opening=self.folder.name,array=key)
        arr=np.empty(spec['shape'],dtype=spec['dtype']);view=memoryview(arr.reshape(-1)).cast('B')
        with subprocess.Popen(['zstd','-q','-dc',str(self.folder/f'{key}.zst')],stdout=subprocess.PIPE,stderr=subprocess.PIPE) as child:
            offset=0
            while offset<len(view):
                got=child.stdout.readinto(view[offset:offset+16*2**20])
                if not got:raise RuntimeError(f'Truncated {key}')
                offset+=got
            assert not child.stdout.read(1) and child.wait()==0
        assert hashlib.sha256(view).hexdigest()==spec['sha256']
        result=torch.from_numpy(arr);self.cache[seat]=result
        self.log(stage='policy_array_ready',opening=self.folder.name,array=key,bytes=len(view),seconds=time.perf_counter()-started)
        return result


def lazy_plan(folder,log):
    receipt=json.loads((folder/'complete.json').read_text())
    assert sha(folder/'metadata.pt')==receipt['metadata_sha256']
    plan=CommittedPlan.__new__(CommittedPlan)
    plan.__dict__.update(torch.load(folder/'metadata.pt',map_location='cpu',weights_only=False))
    for name in ('p','own','bounds'):setattr(plan,name,LazyArrays(folder,receipt,name,log))
    return plan


class Policies:
    def __init__(self,log):
        from scripts.run_pbs_five_search import setup
        self.d,self.t,self.c,net=setup()
        torch.set_num_threads(4)
        self.nets={str(ORIGINAL_M):net};self.plans={};self.players={};self.log=log
        from scripts.pbs55_runtime import Opponent55
        self.hybrid=Opponent55(ROOT/'artifacts/reference_hybrid152k/average_policy')
        self.players['H152']=[self.hybrid,self.hybrid]

    def __getitem__(self,name):
        if name in self.players:return self.players[name]
        spec=SPEC[name];folder=spec['opening'];source=str(spec['matrix'])
        if source not in self.nets:
            from scripts import run_pbs_five_search as base
            old=base.SOURCE
            try:
                base.SOURCE=spec['matrix'];self.nets[source]=base.setup()[3]
            finally:base.SOURCE=old
            torch.set_num_threads(4)
        if str(folder) not in self.plans:self.plans[str(folder)]=lazy_plan(folder,self.log)
        plan=self.plans[str(folder)]
        receipt=plan.p.receipt
        if name in ('G100','G50'):
            assert receipt['identity']['matrix_sha256']==sha(spec['matrix'])
        else:
            assert receipt['identity']['source']==hashlib.sha256(self.nets[source].call_payoff.cpu().numpy().tobytes()).hexdigest()
        opts=dict(updates=spec['updates'],extra_edges=spec['extra'],progress=lambda r:self.log(stage='later_search',policy=name,**r))
        cls=FastExplicitChoiceSearch;policy=CommittedPolicy
        if name in ('G100','G50'):
            opts.update(passes=4,selection_updates=16)
            cls=LargeChoiceSearch
        if name=='G50':cls=RegularizedSearch;policy=RegularizedPolicy;opts['alpha']=.5
        search=cls(self.d,self.t,self.nets[source],**opts)
        self.players[name]=[policy(search,s,plan.block(s),max_blocks=32) for s in (0,1)]
        return self.players[name]

    def legacy(self,smoke=False):
        # Reuse the frozen namespace from the November 16 matrix. Never rewrite it.
        import sys
        from scripts.pbs_matrix_extension import make_agent
        folder=ROOT/'artifacts/pbs_matrix_extension_20261116/private_source'
        assert (folder/'matrix_legacy/run_pbs_pairwise_matrix.py').exists()
        sys.path.insert(0,str(folder))
        return make_agent('A011',self.d,self.t,self.c,{'H152':str(ROOT/'artifacts/reference_hybrid152k/average_policy')},smoke=smoke)
