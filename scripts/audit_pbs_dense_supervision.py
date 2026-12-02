"""Finite weighting audit on existing dense teacher labels; no new solves."""
import argparse
import os
import subprocess
import sys
import time
import traceback
import torch
from scripts.run_pbs_context_research import ROOT, OUT, setup, atomic, event, read, clean
from scripts.control_pbs_leaf_study import identity, same
from scripts.pbs_m_refit import MatrixData
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
from scripts.pbs_context_m import ContextM


def run():
    d,t,c,original=setup();folder=OUT/'dense_supervision'
    rows=[];matrices=[]
    for name in read(folder/'manifest.json')['files']:
        item=torch.load(folder/name,map_location='cpu',weights_only=False)
        rows.extend(item['rows']);matrices.append(item['matrices'])
    target=torch.cat(matrices).to(d);ds=MatrixData(d,rows)
    old=MatrixData(d,torch.load(OUT.parent/'matrix_refit_20261125/frontier_rows.pt',map_location='cpu',weights_only=False))
    base=(original.call_utility+original.correction).clamp(-1,1).detach()
    result=dict(recipe=dict(updates=4000,batch=32,lr=.0003,seed=26112677,
        purpose='Separate posterior-only payoff supervision from off-posterior weighting, and check target semantics.',
        split='All variants of each history together; reused exploratory validation set.'))
    with torch.no_grad():
        own=torch.where(ds.actor[:,None]==0,ds.x,ds.y);other=torch.where(ds.actor[:,None]==0,ds.y,ds.x)
        den_a=(other@d.T).clamp_min(1e-30);den_b=(own@d).clamp_min(1e-30)
        exact=original.call_utility[ds.last]
        qa=torch.bmm(target*d,other[:,:,None]).squeeze(-1)/den_a
        qb=-torch.bmm(own[:,None],target*d).squeeze(1)/den_b
        qc=torch.bmm(exact*d,other[:,:,None]).squeeze(-1)/den_a
        choose=(qa>=qc).float()
        va=torch.maximum(qa,qc)
        vb=-torch.bmm(own[:,None],(choose[:,:,None]*target+(1-choose[:,:,None])*exact)*d).squeeze(1)/den_b
        def packed(a,b):return torch.cat((torch.where(ds.actor[:,None]==0,a,b),torch.where(ds.actor[:,None]==0,b,a)),1)
        def error(v,weight):return float(((v-ds.target).square()*weight).sum(1).mean())**.5
        result['oracle_checks']=dict(raw_profile_posterior_rmse=error(packed(qa,qb),ds.posterior),
            call_envelope_posterior_rmse=error(packed(va,vb),ds.posterior),
            call_envelope_fit_rmse=error(packed(va,vb),ds.weights),
            note='Oracle uses a distinct target matrix for each PBS. This checks semantics, not generalization.')
        del own,other,den_a,den_b,exact,qa,qb,qc,choose,va,vb
    result['arms']={};atomic(OUT/'dense_supervision_audit.json',result)
    for name,kind,objective,offweight in [
        ('vector','dense','vector',0.),
        ('posterior_matrix','dense','matrix',0.),
        ('mixed_matrix','dense','matrix',.5),
        ('conditional_posterior_matrix','global4','matrix',0.)]:
        torch.manual_seed(261126);gen=torch.Generator(device=d.device).manual_seed(26112677)
        if kind=='dense':
            net=ChoiceMatrixValue(d,t);net.correction.data.copy_(original.correction)
        else:net=ContextM(d,t,base,kind).to(d.device)
        opt=torch.optim.Adam(net.parameters(),lr=.0003);curve=[];start=time.perf_counter()
        def matrix(ix):
            if kind=='dense':return (net.call_utility+net.correction).clamp(-1,1)[ds.last[ix]]
            own=torch.where(ds.actor[ix,None]==0,ds.x[ix],ds.y[ix]);other=torch.where(ds.actor[ix,None]==0,ds.y[ix],ds.x[ix])
            gate=net.gate(ds.last[ix],own,other)
            return (net.matrices()[ds.last[ix]]*gate.permute(0,2,1)[:,:,:,None]).sum(1)
        def posterior(ix):
            own=torch.where(ds.actor[ix,None]==0,ds.x[ix],ds.y[ix]);other=torch.where(ds.actor[ix,None]==0,ds.y[ix],ds.x[ix])
            w=own[:,:,None]*other[:,None]*d
            return w/w.sum((1,2),keepdim=True).clamp_min(1e-30)
        for step in range(4001):
            if step in (0,500,1500,4000):
                with torch.no_grad():
                    metrics={}
                    for split,ids in [('train',ds.train),('valid',ds.valid)]:
                        m=ds.metrics(net,ids);pe=[];oe=[]
                        for ix in ids.split(32):
                            err=(matrix(ix)-target[ix]).square()
                            pe.extend((err*posterior(ix)).sum((1,2)).cpu().tolist())
                            oe.extend((err*d/d.sum()).sum((1,2)).cpu().tolist())
                        m['matrix_posterior_rmse']=(sum(pe)/len(pe))**.5
                        m['matrix_compatibility_rmse']=(sum(oe)/len(oe))**.5
                        metrics[split]=m
                    metrics['old_frontier']=old.metrics(net,old.valid)
                row=dict(step=step,metrics=metrics,seconds=time.perf_counter()-start);curve.append(row)
                result['arms'][name]=dict(kind=kind,objective=objective,off_posterior_weight=offweight,curve=curve)
                atomic(OUT/'dense_supervision_audit.json',result)
                event(stage='supervision_weight_audit',arm=name,step=step,target=4000,
                    train_rmse=metrics['train']['weighted_rmse'],valid_rmse=metrics['valid']['weighted_rmse'])
            if step==4000:break
            ix=ds.train[torch.randint(len(ds.train),(32,),generator=gen,device=d.device)]
            if objective=='vector':
                pred=net.predict(ds.last[ix],ds.x[ix],ds.y[ix],ds.actor[ix])
                loss=((pred-ds.target[ix]).square()*ds.weights[ix]).sum(1).mean()
            else:
                weights=(1-offweight)*posterior(ix)+offweight*d/d.sum()
                loss=((matrix(ix)-target[ix]).square()*weights).sum((1,2)).mean()
            m=(net.call_utility+net.correction).clamp(-1,1)[:,None] if kind=='dense' else net.matrices()
            loss=loss+.001*(m-base[:,None]).square().mean()
            assert bool(torch.isfinite(loss))
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
            with torch.no_grad():
                if kind=='dense':net.correction.copy_((net.call_utility+net.correction).clamp(-1,1)-net.call_utility)
                else:net.experts.clamp_(-1,1)
        del net,opt;clean()
    atomic(OUT/'queue.json',dict(stage='complete',note='Finite data and local-policy audits complete. No new whole-game candidate promoted.'))
    event(stage='supervision_weight_audit_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        old=read(OUT/'supervision_audit_launch.json');assert not(old and same(old))
        with (OUT/'supervision_audit.log').open('a') as f:
            q=subprocess.Popen([sys.executable,'-u','-m','scripts.audit_pbs_dense_supervision'],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True,
                env=dict(os.environ,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))
        atomic(OUT/'supervision_audit_launch.json',identity(q.pid));print(q.pid)
    else:
        try:
            while same(read(OUT/'grafted_gap_launch.json')):time.sleep(5)
            assert read(OUT/'queue.json').get('stage')=='complete'
            atomic(OUT/'queue.json',dict(stage='supervision_weight_audit',note='Finite four-arm audit using saved labels, no teacher collection or saved model exports.'))
            run()
        except BaseException:
            event(stage='failed',error=traceback.format_exc());atomic(OUT/'queue.json',dict(stage='failed',error=traceback.format_exc()));raise
