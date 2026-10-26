"""Independent recursive update oracle and lossless storage checks on the GPU."""
from itertools import combinations
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.cfr69_four_storage import ColumnWriter, FourValueStore
from scripts.cfr69_p2_four_solver import FourActionCFR


def check(root, library, cached=False, no_j=False, dense_columns=2):
    rng = np.random.default_rng(773)
    k,n = 7,3
    pairs = np.asarray(list(np.ndindex(n,n)),np.int16)
    public4 = np.asarray(list(combinations(range(k),4)))
    truth = rng.integers(0,2,(k,n,n),dtype=np.uint8)
    dense = rng.uniform(-1,1,(len(public4),len(pairs),dense_columns)).astype(np.float16)
    actions = np.where(rng.random((len(public4),n)) < .6,-1,k-1)
    actions[public4[:,-1] == k-1] = -1
    call = np.where(truth[public4[:,-1,None],pairs[:,0],pairs[:,1]],-1.,1.).astype(np.float16)
    response = rng.uniform(-1,1,call.shape).astype(np.float16)
    calls = actions[:,pairs[:,0]] == -1
    response[calls] = call[calls]
    for col in range(dense_columns+1):
        path = root/f'column_{col}'
        writer = ColumnWriter(path,pairs,k,n,'dense' if col<dense_columns else 'responder',{'test':True,'column':col})
        for lo in range(0,len(public4),8):
            ids = np.arange(lo,min(lo+8,len(public4)))
            args = dict(first_actions=actions[ids],call_values=call[ids]) if col==dense_columns else {}
            vals = dense[ids,:,col] if col<dense_columns else response[ids]
            writer.write(f'b_{lo}',ids,vals,**args)
            writer.write(f'b_{lo}',ids,vals,**args)  # Identical restart is idempotent.
        writer.finish()
    store = FourValueStore(k,n,pairs,truth,public4[:,-1],library,threads=4,dense_columns=1 if no_j else dense_columns)
    for col in ([0,dense_columns] if no_j else range(dense_columns+1)):
        store.load(root/f'column_{col}',slot=col if col<dense_columns else None)
    expected = np.concatenate((dense,call[:,:,None],response[:,:,None]),axis=2)
    if no_j: expected=expected[:,:,[0,dense_columns,dense_columns+1]]
    p = torch.arange(len(public4),device='cuda').repeat_interleave(len(pairs))
    h = torch.arange(len(pairs),device='cuda').repeat(len(public4))
    actual = store.lookup(p,h).cpu().numpy().reshape(expected.shape)
    np.testing.assert_array_equal(actual,expected)
    for option in range(store.menu_options):
        got = store.lookup(p,h,torch.full_like(p,option)).cpu().numpy().reshape(call.shape)
        np.testing.assert_array_equal(got,expected[:,:,option])
    store.present[0] = 0
    try: store.lookup(p[:1],h[:1])
    except ValueError: pass
    else: raise AssertionError('Missing data silently accepted')
    store.present[0] = (1 << (1 if no_j else dense_columns)) - 1
    try: store.lookup(torch.ones(1,device='cuda',dtype=torch.long),torch.full((1,),-1,device='cuda',dtype=torch.long))
    except ValueError: pass
    else: raise AssertionError('Incompatible hand pair aliased another public history')

    def rows(histories,opening=False):
        out = rng.random((len(histories),n,k+1)).astype(np.float32)
        for i,hist in enumerate(histories):
            if not len(hist): out[i,:,0] = 0
            else: out[i,:,1:int(hist[-1])+2] = 0
        out /= out.sum(2,keepdims=True)
        return out
    p2 = list(combinations(range(k),2)); p3=list(combinations(range(k),3))
    op = rows([()])[0,:,1:]
    first = rows([(c,) for c in range(k)])
    res = rows(p2)
    sec = rows(p3)
    packed = np.concatenate([v[:,[0]+list(range(h[-1]+2,k+1))].ravel() for h,v in zip(p3,sec)])
    fallback = {key:torch.as_tensor(value,device='cuda') for key,value in
                dict(open=op,first=first.reshape(-1,k+1),response=res.reshape(-1,k+1),second=packed).items()}
    engine = SimpleNamespace(device='cuda',n_claims=k,hands=list(range(n)),
                             claim_indices=torch.arange(k,device='cuda'),
                             truth=torch.as_tensor(truth.astype(bool),device='cuda'))
    solver = FourActionCFR(engine,pairs,np.full(len(pairs),1/len(pairs)),store,fallback=fallback,cached_opponent=cached)
    menu_raw=rng.random(tuple(solver.menu_regret.shape)).astype(np.float32)
    menu_raw[::4]=0
    solver.menu_regret.copy_(torch.from_numpy(menu_raw))
    mass=menu_raw.sum(1,keepdims=True)
    menu_probs=np.divide(menu_raw,mass,out=np.zeros_like(menu_raw),where=mass>0)
    menu_probs[mass[:,0]==0,0]=1
    solver.sample = lambda probs: probs.argmax(1)
    solver.iteration = 3
    if cached:
        solver.refresh_opponent()
        # Check compiled inverse CDF against the direct dense oracle, including
        # zero-probability slots and exact CDF boundaries.
        starts=torch.tensor([0,0,0,4,4],device='cuda')
        width=torch.tensor([4,4,4,2,2],device='cuda')
        cdf=torch.tensor([0.,.2,.2,1.,.1,1.],device='cuda')
        u=torch.tensor([0.,.2,.99,0.,.1],device='cuda')
        np.testing.assert_array_equal(solver.fast_sample(cdf,starts,width,u).cpu().numpy(),[1,3,3,0,1])
        # Both traversal implementations now use the same deterministic draws.
        def pick_argmax(cdf,start,width,unused):
            pos=torch.arange(k+1,device='cuda')[None]
            valid=pos<width[:,None]
            ix=start[:,None]+torch.minimum(pos,width[:,None]-1)
            cumulative=cdf[ix]
            probs=cumulative-torch.cat((torch.zeros((len(start),1),device='cuda'),cumulative[:,:-1]),dim=1)
            return (probs*valid).argmax(1)
        solver.fast_sample=pick_argmax
    deals = pairs[[0,3,4,8,3]]
    gpu_deals = tuple(torch.as_tensor(deals[:,i].astype(np.int64),device='cuda') for i in (0,1))
    solver.p1_batch(len(deals),value_batch=7,parent_batch=5,deals=gpu_deals)
    if cached: solver.finish_second_average()
    solver.p2_batch(len(deals),value_batch=7,parent_batch=5,deals=gpu_deals)
    reference = {name:np.zeros(tuple(getattr(solver,name).shape),np.float64) for name in
                 ('open_delta','response_delta','menu_delta','first_delta','second_delta','first_average','second_average')}
    p2id = {h:i for i,h in enumerate(p2)}; p3id={h:i for i,h in enumerate(p3)}
    p4id={tuple(h):i for i,h in enumerate(public4)}
    offsets=solver.second_offsets.cpu().numpy()
    def walk(history,h0,h1,traverser):
        depth=len(history)
        if depth==4:
            pub=p4id[history]
            val=expected[pub,h0*n+h1].astype(np.float64)
            probs=menu_probs[pub*n+h0]
            if traverser==0:
                mean=probs@val
                reference['menu_delta'][pub*n+h0] += val-mean
                return float(mean)
            return -float(val[probs.argmax()])
        actor=depth%2
        hand=h1 if actor else h0
        actions=list(range(k)) if depth==0 else [-1]+list(range(history[-1]+1,k))
        if depth==0: probs=op[hand]; name='open'; row=hand; idx=np.arange(k)
        elif depth==1: probs=first[history[0],hand]; name='first'; row=history[0]*n+hand; idx=np.array(actions)+1
        elif depth==2: probs=res[p2id[history],hand]; name='response'; row=p2id[history]*n+hand; idx=np.array(actions)+1
        else:
            probs=sec[p3id[history],hand]; name='second'; row=None; idx=np.array(actions)+1
        legal_probs=probs if depth==0 else probs[idx]
        def child(action):
            if action==-1:
                p1=(1. if truth[history[-1],h0,h1] else -1.) * (1 if actor else -1)
                return p1 if traverser==0 else -p1
            return walk(history+(action,),h0,h1,traverser)
        if actor==traverser:
            values=np.array([child(a) for a in actions])
            mean=legal_probs@values
            delta=values-mean
            if depth==3:
                off=offsets[p3id[history]]+hand*len(actions)
                reference['second_delta'][off:off+len(actions)] += delta
            else: reference[name+'_delta'][row,idx] += delta
            return mean
        if actor==1:
            if depth==3:
                off=offsets[p3id[history]]+hand*len(actions)
                reference['second_average'][off:off+len(actions)] += solver.iteration*legal_probs
            else: reference['first_average'][row,idx] += solver.iteration*legal_probs
        return child(actions[int(legal_probs.argmax())])
    for traverser in (0,1):
        for h0,h1 in deals: walk((),int(h0),int(h1),traverser)
    errors={}
    for name,ref in reference.items():
        actual=getattr(solver,name).cpu().numpy()
        errors[name]=float(np.abs(actual-ref).max(initial=0))
        np.testing.assert_allclose(actual,ref,atol=3e-5,rtol=1e-5,err_msg=name)
    solver.export_p2(root/'export')
    second=np.load(root/'export/p2_second_packed.npy')
    for i,hist in enumerate(p3):
        width=k-hist[-1]
        probs=second[offsets[i]:offsets[i]+n*width].reshape(n,width)
        np.testing.assert_allclose(probs.sum(1),1,atol=2e-6)
    print(json.dumps({'cached_opponent':cached,'storage_bitwise_equal':True,'selected_bitwise_equal':True,
                      'missing_data_rejected':True,'recursive_update_max_errors':errors,
                      'export_normalized':True},indent=2))


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument('--output',required=True); ap.add_argument('--library',required=True)
    ap.add_argument('--cached-opponent',action='store_true')
    ap.add_argument('--no-j',action='store_true')
    ap.add_argument('--dense-columns',type=int,default=2)
    a=ap.parse_args(); check(Path(a.output),Path(a.library),a.cached_opponent,a.no_j,a.dense_columns)
