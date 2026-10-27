"""Exact, CPU-only inspection of a frozen 18e average; never edits the source policy."""
import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from liars_poker.serialization import load_policy
from liars_poker.policies.neural import compile_neural_to_dense
from liars_poker.algo.br_exact_dense_to_dense import BestResponseComputerDense

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--policy',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--expected',type=float,required=True)
    ap.add_argument('--thresholds',type=float,nargs='+',default=[.0001,.001,.005,.01,.02])
    ap.add_argument('--thresholds-only',action='store_true',help='Skip near-pure and argmax controls.')
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    if any(not 0<t<.05 for t in a.thresholds):ap.error('Thresholds must be between 0 and 0.05.')
    start=time.time();p,spec=load_policy(str(a.policy));assert spec.allow_exact
    d=compile_neural_to_dense(p,batch_size=65536);original=d.S.copy()
    br=BestResponseComputerDense(spec,d,store_state_values=False)
    joint=br.hand_weights[:,None]*br.card_removal_mat;joint/=joint.sum()
    labels=['CALL']+[f'{kind} {value}' for kind,value in d.rules.claims]+['EXACT']
    def reach(l0,l1):
        w0=l0*(l1@joint.T);w1=l1*(l0@joint)
        return np.where((d.popcount%2==0)[:,None],w0,w1)
    own=reach(d.L_pid0,d.L_pid1)
    result=dict(policy=str(a.policy),hands=d.hands,actions=labels,opening=original[0].tolist(),
        opening_marginal=(joint.sum(1)@original[0]).tolist(),expected_baseline=a.expected,
        variants=[],reach_summaries={},examples={})
    def save():
        tmp=a.output/'summary.tmp';tmp.write_text(json.dumps(result,indent=2));tmp.replace(a.output/'summary.json')
    def summary(w):
        rows=[];mx=original.max(2)
        for seat in (0,1):
            weights=w*(d.popcount%2==seat)[:,None];den=weights.sum()
            rows.append(dict(seat=seat,expected_decisions=float(den),
                dominant_99_fraction=float(weights[mx>=.99].sum()/den),
                dominant_999_fraction=float(weights[mx>=.999].sum()/den),
                genuinely_mixed_fraction_max_below_95=float(weights[mx<.95].sum()/den),
                expected_exact_actions=float((weights*original[:,:,-1]).sum()),
                expected_call_actions=float((weights*original[:,:,0]).sum())))
        return rows
    def examples(w,mask,n=16):
        priority=np.where(mask,w,0);ids=np.argsort(priority.ravel())[-n:][::-1];out=[]
        for idx in ids:
            hid,hand=np.unravel_index(idx,priority.shape)
            if priority[hid,hand]<=0:continue
            row=original[hid,hand]
            out.append(dict(history=[labels[c+1] for c in range(d.k) if hid&(1<<c)],
                hand=d.hands[hand],seat=int(d.popcount[hid]%2),reach=float(w[hid,hand]),
                actions={labels[j]:float(row[j]) for j in row.argsort()[::-1][:8] if row[j]>1e-5}))
        return out
    mx=original.max(2);nonroot=np.arange(len(d.S))[:,None]>0
    result['reach_summaries']['self_play']=summary(own)
    result['examples']['mixed_self_play']=examples(own,(mx<.95)&nonroot)
    result['examples']['nearly_pure_self_play']=examples(own,(mx>=.99)&(mx<1)&nonroot)
    variants=[('original',None)]+[(f'drop_below_{t:g}',t) for t in a.thresholds]
    if not a.thresholds_only:variants += [('snap_max_ge_0.99','snap'),('argmax_everywhere','argmax')]
    for name,threshold in variants:
        t=time.time();d.S[:]=original
        if isinstance(threshold,float):
            d.S[d.S<threshold]=0
            total=d.S.sum(2,keepdims=True);assert (total>0).all()
            d.S/=total
        elif threshold in ('snap','argmax'):
            selected=mx>=.99 if threshold=='snap' else np.ones_like(mx,dtype=bool)
            hh,xx=np.nonzero(selected);chosen=original[hh,xx].argmax(1)
            d.S[hh,xx]=0;d.S[hh,xx,chosen]=1
        assert np.max(np.abs(d.S.sum(2)-1))<1e-5
        assert not np.any(d.S[~np.broadcast_to(d.legal_mask[:,None,:],d.S.shape)])
        br.solve();p1,p2=br.exploitability();x=p1+p2-1
        tv=np.abs(d.S-original).sum(2)/2
        row=dict(name=name,exploitability=x,p_first=p1,p_second=p2,seconds=time.time()-t,
            selfplay_expected_total_variation=float((own*tv).sum()))
        result['variants'].append(row)
        if name=='original':
            assert abs(x-a.expected)<1e-7,(x,a.expected)
            attacked=reach(d.L_pid0,br.br_policy.L_pid1)
            other=reach(br.br_policy.L_pid0,d.L_pid1)
            attacked[d.popcount%2==1]=other[d.popcount%2==1]
            result['reach_summaries']['each_seat_against_own_exact_BR']=summary(attacked)
            result['examples']['mixed_against_exact_BR']=examples(attacked,(mx<.95)&nonroot)
        save();print(json.dumps(row),flush=True)
    result['seconds']=time.time()-start;save()

if __name__=='__main__':main()
