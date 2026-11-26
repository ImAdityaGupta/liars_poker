"""Frozen overnight teacher -> separate projected M -> committed-policy eval.

All stages are restartable and write only matrix_refit_20261125. The original
matrix, teacher checkpoint, openings and scores are immutable inputs.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
from collections import Counter
import gc
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LAB = ROOT/'artifacts/pbs_sog_learning_lab_20261121'
OLD = LAB/'large_opening_20261125'
OUT = LAB/'matrix_refit_20261125'
SOURCE = LAB/'matrix_fit_review_20261122/projected_payoff.pt'
from scripts.control_pbs_leaf_study import atomic, utc


def read(p):return json.loads(p.read_text()) if p.exists() else {}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(16*2**20), b''):h.update(chunk)
    return h.hexdigest()


def event(**data):
    row = dict(utc=utc(), **data)
    atomic(OUT/'status.json', row)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row), flush=True)


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    original = sha(SOURCE)
    copy = OUT/'original_M.pt'
    if not copy.exists():shutil.copy2(SOURCE, copy)
    assert sha(copy) == original
    checkpoint = read(OLD/'checkpoint.pt.json')
    assert checkpoint['counter'] == 8192
    assert checkpoint['identity'] == read(OLD/'manifest.json')
    info = dict(version=2, teacher_updates=8192, teacher=str(OLD),
        teacher_checkpoint_identity=checkpoint, source_sha256=original,
        labels='frozen coherent average profile, including averaged artificial CALL/M',
        selection='unique histories, ply-stratified 50/25/25 ordinary/P1-BR/P2-BR proposals',
        target_count=32768, frontier_queries=256,
        frontier_teacher=dict(updates=1024,extra_edges=65536,stages=4,batch=16,
            identity='new unprotected joint PBS solve with frozen overnight M'),
        fit=dict(lr=.003, updates=4000, batch=128,
            internal=32, frontier=32, replay=64, ridge=.001, projection=True, seed=251125),
        policy=dict(updates=4096, initialization='cold on fixed teacher tree',
            later_edges=65536, later_updates=1024, commit_to_frontier=True),
        code={n:sha(ROOT/'scripts'/n) for n in ('pbs_m_refit.py','run_pbs_m_refit.py')})
    prev = read(OUT/'manifest.json')
    if prev and prev.get('version')==1:
        assert not (OUT/'fit_complete.json').exists()
        assert prev['source_sha256']==info['source_sha256']
        assert prev['teacher_checkpoint_identity']==info['teacher_checkpoint_identity']
        atomic(OUT/'manifest_v1_before_coverage_review.json',prev)
        atomic(OUT/'manifest.json',info);prev=info
    if prev:assert prev == info, 'Frozen refit recipe changed'
    else:atomic(OUT/'manifest.json', info)
    return info


def setup(source=None):
    import torch
    from scripts import run_pbs_five_search as base
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    base.SOURCE = source or OUT/'original_M.pt'
    return base.setup()


def load_teacher(d, t, net):
    from scripts.run_pbs_five_search import checkpoint_load, clean
    from scripts.pbs_large_tree import LargeTree
    from scripts.pbs_large_choice import LargeChoiceEngine
    event(stage='loading_teacher_checkpoint')
    state = checkpoint_load(OLD/'checkpoint.pt.zst', read(OLD/'manifest.json'))
    assert state is not None and state['counter'] == 8192
    atomic(OUT/'topology.json', dict(extensions=state['extensions'],
        used=state['used'], stages=state['stages']))
    tree = LargeTree(t.shape[-1], -1, 0, d.device, 4, state['extensions'])
    e = LargeChoiceEngine(tree, d, t, net=net, graph=False)
    e.leaf_rows = 65536
    x = d.new_full((1,len(d)),1/len(d)); e.configure(x,x)
    # Current regrets are irrelevant to frozen-average inspection.
    e.reg.clear(); e.p.clear(); e.choice_reg = None; e.choice_p = None
    for dst, src in zip(e.sums, state['sums']):dst.copy_(src)
    e.choice_sum.copy_(state['choice_sum']); e.counter.fill_(8192)
    del state
    clean()
    return e


def extract():
    import numpy as np
    import torch
    from scripts.pbs_m_refit import freeze_average, proposal_scores, select_nodes, backup_values, normalized_targets
    prepare()
    if (OUT/'dataset.json').exists():
        event(stage='teacher_dataset_reused', **read(OUT/'dataset.json')); return
    began = time.perf_counter()
    with torch.no_grad():
        d,t,c,net = setup(); e = load_teacher(d,t,net)
        event(stage='reconstructing_teacher_average', edges=e.tree.e)
        p,reach = freeze_average(e)
        # Byte parity with the verified playable export, not only category totals.
        receipt = read(OLD/'opening_8192/complete.json')
        for seat in (0,1):
            raw = p[seat].cpu().contiguous().numpy()
            assert hashlib.sha256(memoryview(raw.reshape(-1)).cast('B')).hexdigest() == receipt['arrays'][f'p{seat}']['sha256']
            del raw
        tree=e.tree
        depth=np.fromiter((m.bit_count() for m in tree.masks),np.int64,count=tree.n)
        degree=tree.degrees.cpu().numpy()
        candidates=np.flatnonzero((degree>1)&(depth>=2))
        ids=torch.tensor(candidates,device=d.device)
        event(stage='selecting_teacher_positions', candidates=len(candidates), requested=32768)
        scores=proposal_scores(e,p,reach,ids,event)
        valid=scores[0]>1e-30
        candidates,scores=candidates[valid],scores[:,valid]
        local,weights=select_nodes(candidates,depth[candidates],scores,32768)
        chosen=candidates[local]
        ii=torch.tensor(chosen,device=d.device)
        rx,ry=[r[0,ii].clone() for r in reach]
        raw_values=[];root_values=[]
        for seat in (0,1):
            event(stage='backing_up_teacher_average', seat=seat, positions=len(chosen))
            v,_=backup_values(e,p,reach,seat)
            root_values.append(v[:,0].cpu())
            raw_values.append(v[0,ii].clone());del v
        x,y,vs,support=normalized_targets(d,rx,ry,*raw_values)
        masses=(y@d.T,x@d)
        joint=(x*masses[0]).sum(1)
        zero=((vs[0]*x*masses[0]).sum(1)+(vs[1]*y*masses[1]).sum(1))/joint
        maxzero=float(zero.abs().max()); vmax=max(float(v.abs().max()) for v in vs)
        assert maxzero<3e-5, f'Incoherent teacher targets: {maxzero}'
        assert vmax<1.0001, f'Unbounded teacher targets: {vmax}'
        x,y,v0,v1=[z.cpu() for z in (x,y,*vs)]
        actors=tree.actors[ii].cpu().tolist();lasts=tree.lasts[ii].cpu().tolist()
        rows=[]
        for j,node in enumerate(chosen):
            rows.append(dict(key=f'overnight8192:{tree.masks[node]}',
                history=int(tree.masks[node]),ply=int(depth[node]),last=lasts[j],actor=actors[j],
                x=x[j].clone(),y=y[j].clone(),v0=v0[j].clone(),v1=v1[j].clone(),
                teacher_reach=float(scores[0,local[j]]),proposal_weight=float(weights[local[j]]),
                teacher_updates=8192,target_kind='expanded_average_profile',
                explicit_actions=int(degree[node])))
        assert len({r['history'] for r in rows})==len(rows)
        torch.save(rows,OUT/'teacher_rows.pt')
        report=dict(rows=len(rows),scalar_targets=len(rows)*2*len(d),
            candidates=len(candidates),by_ply=dict(Counter(str(r['ply']) for r in rows)),
            by_claim=dict(Counter(str(r['last']) for r in rows)),
            by_actor=dict(Counter(str(r['actor']) for r in rows)),
            teacher_zero_sum_max=maxzero,teacher_value_abs_max=vmax,
            playable_average_sha256_match=True,seconds=time.perf_counter()-began,
            sha256=sha(OUT/'teacher_rows.pt'))
        atomic(OUT/'dataset.json',report)
        event(stage='teacher_dataset_complete',**report)


def frontier():
    import numpy as np
    import torch
    from scripts.pbs_m_refit import freeze_average, proposal_scores, select_nodes
    from scripts.pbs_large_search import LargeChoiceSearch
    from scripts.run_pbs_five_search import clean
    prepare()
    if (OUT/'frontier_complete.json').exists():
        event(stage='frontier_targets_reused',**read(OUT/'frontier_complete.json'));return
    with torch.no_grad():
        d,t,c,net=setup()
        path=OUT/'frontier_inputs.pt'
        if not path.exists():
            e=load_teacher(d,t,net);p,reach=freeze_average(e);tree=e.tree
            ids=tree.boundary
            scores=proposal_scores(e,p,reach,ids,event)
            nodes=ids.cpu().numpy();depth=np.array([tree.masks[n].bit_count() for n in nodes])
            valid=(scores[0]>1e-30)&(tree.lasts[ids].cpu().numpy()<t.shape[-1]-1)
            nodes,depth,scores=nodes[valid],depth[valid],scores[:,valid]
            chosen,weight=select_nodes(nodes,depth,scores,256,seed=251126)
            take=nodes[chosen];ii=torch.tensor(take,device=d.device)
            x,y=[r[0,ii].clone() for r in reach]
            x=x/x.sum(1,keepdim=True);y=y/y.sum(1,keepdim=True)
            xx,yy=x.cpu(),y.cpu();last=tree.lasts[ii].cpu().tolist()
            inputs=[dict(history=int(tree.masks[n]),ply=int(depth[chosen[j]]),last=last[j],actor=0,
                x=xx[j].clone(),y=yy[j].clone(),teacher_reach=float(scores[0,chosen[j]]),
                key=f'frontier8192:{tree.masks[n]}') for j,n in enumerate(take)]
            torch.save(inputs,path)
            del e,p,reach,tree,x,y,xx,yy,ids,ii;clean()
            event(stage='frontier_inputs_saved',rows=len(inputs),by_ply=dict(Counter(str(r['ply']) for r in inputs)))
        else:inputs=torch.load(path,map_location='cpu',weights_only=False)
        groups={}
        for row in inputs:groups.setdefault((row['actor'],row['last']),[]).append(row)
        rows=[];reports=[];started=time.perf_counter()
        for (actor,last),group in sorted(groups.items()):
            for begin in range(0,len(group),16):
                name=f'a{actor}_c{last}_b{begin}'
                cache=OUT/'frontier_batches'/f'{name}.pt'
                if cache.exists():
                    result=torch.load(cache,map_location='cpu',weights_only=False)
                    rows.extend(result['rows']);reports.append(result['metrics']);continue
                rr=group[begin:begin+16]
                x=torch.stack([r['x'] for r in rr]).to(d);y=torch.stack([r['y'] for r in rr]).to(d)
                start=time.perf_counter()
                def progress(data):event(stage='frontier_teacher_search',completed=len(rows),requested=len(inputs),**data)
                q=LargeChoiceSearch(d,t,net,updates=1024,extra_edges=65536,passes=4,
                    selection_updates=16,progress=progress).solve(rr[0]['history'],x,y)
                mass=(y@d.T,x@d);joint=(x*mass[0]).sum(1)
                v=[q.values[s][:,0]/mass[s].clamp_min(1e-30) for s in (0,1)]
                zero=((v[0]*x*mass[0]).sum(1)+(v[1]*y*mass[1]).sum(1))/joint
                gap=sum((q.br[s][:,0]*(x,y)[s]).sum(1) for s in (0,1))/joint
                assert float(zero.abs().max())<3e-5
                assert max(float(z.abs().max()) for z in v)<1.0001
                vv=[z.cpu() for z in v]
                output=[dict(r,v0=vv[0][i].clone(),v1=vv[1][i].clone(),
                    target_kind='extra_joint_pbs_solve',teacher_updates=1024,
                    local_gap=float(gap[i]),shared_tree_batch=len(rr)) for i,r in enumerate(rr)]
                metrics=dict(batch=len(rr),last=last,edges=q.e.tree.e,
                    seconds=time.perf_counter()-start,mean_gap=float(gap.mean()),max_gap=float(gap.max()),
                    max_zero_sum=float(zero.abs().max()))
                cache.parent.mkdir(parents=True,exist_ok=True)
                torch.save(dict(rows=output,metrics=metrics),cache)
                rows.extend(output);reports.append(metrics)
                atomic(OUT/'frontier_progress.json',dict(completed=len(rows),requested=len(inputs),batches=reports))
                event(stage='frontier_teacher_batch_complete',completed=len(rows),requested=len(inputs),**metrics)
                del q,x,y,v,vv,mass,joint,zero,gap;clean()
        torch.save(rows,OUT/'frontier_rows.pt')
        result=dict(rows=len(rows),seconds=time.perf_counter()-started,
            by_ply=dict(Counter(str(r['ply']) for r in rows)),batches=reports,
            mean_local_gap=float(np.mean([r['local_gap'] for r in rows])),
            max_local_gap=max(r['local_gap'] for r in rows))
        atomic(OUT/'frontier_complete.json',result);event(stage='frontier_targets_complete',**result)


def fit():
    import numpy as np
    import torch
    from scripts.pbs_m_refit import MatrixData,validated_replay
    prepare()
    if (OUT/'fit_complete.json').exists():
        event(stage='refit_reused',**read(OUT/'fit_complete.json'));return
    d,t,c,net=setup();net.requires_grad_(True)
    rows=torch.load(OUT/'teacher_rows.pt',map_location='cpu',weights_only=False)
    assert len(rows)>=1024, 'Too few unique teacher histories; inspect coverage first'
    data=MatrixData(d,rows)
    frontier_rows=torch.load(OUT/'frontier_rows.pt',map_location='cpu',weights_only=False)
    query=MatrixData(d,frontier_rows)
    event(stage='loading_historical_replay',new_rows=len(rows))
    old=torch.load(LAB/'matrix_cycles_richer_20261122/checkpoint.pt',map_location='cpu',weights_only=False)
    oldrows=old['replay'];del old
    oldrows,audit=validated_replay(d,oldrows)
    atomic(OUT/'historical_replay_audit.json',audit)
    event(stage='historical_replay_checked',**audit)
    assert len(oldrows)>=512,'Insufficient trustworthy historical replay'
    # A history is held out consistently across both new and historical data.
    replay=MatrixData(d,oldrows)
    opt=torch.optim.Adam(net.parameters(),lr=.003)
    torch.manual_seed(251125)
    curves=[];best=None;began=time.perf_counter()
    for step in range(4001):
        if step in (0,250,1000,2000,4000):
            with torch.no_grad():
                row=dict(step=step,seconds=time.perf_counter()-began,
                    train=data.metrics(net,data.train),valid=data.metrics(net,data.valid),
                    replay_valid=replay.metrics(net,replay.valid),
                    frontier_valid=query.metrics(net,query.valid),frontier_train=query.metrics(net,query.train),
                    by_ply={str(k):data.metrics(net,data.valid[data.ply[data.valid]==k])
                        for k in sorted({r['ply'] for r in rows})})
            curves.append(row)
            row['selection_error']=.5*row['valid']['fit_rmse']+.5*row['frontier_valid']['fit_rmse']
            event(stage='matrix_fitting',**row)
            torch.save(dict(arch='matrix_choice',model={'correction':net.correction.detach().cpu()},
                source_sha256=sha(OUT/'original_M.pt'),teacher_updates=8192,
                fit_step=step,metrics=row),OUT/f'M_step_{step}.pt')
            if step>0 and (best is None or row['selection_error']<best['selection_error']):best=row
            atomic(OUT/'fit_curve.json',curves)
        if step==4000:break
        ix=data.train[torch.randint(len(data.train),(32,),device=d.device)]
        iq=query.train[torch.randint(len(query.train),(32,),device=d.device)]
        iy=replay.train[torch.randint(len(replay.train),(64,),device=d.device)]
        last=torch.cat((data.last[ix],query.last[iq],replay.last[iy]));actor=torch.cat((data.actor[ix],query.actor[iq],replay.actor[iy]))
        x=torch.cat((data.x[ix],query.x[iq],replay.x[iy]));y=torch.cat((data.y[ix],query.y[iq],replay.y[iy]))
        target=torch.cat((data.target[ix],query.target[iq],replay.target[iy]));weights=torch.cat((data.weights[ix],query.weights[iq],replay.weights[iy]))
        pred=net.predict(last,x,y,actor,bounded=False)
        loss=(torch.nn.functional.smooth_l1_loss(pred,target,reduction='none')*weights).sum(1).mean()
        loss=loss+.001*net.correction.square().mean()
        assert bool(torch.isfinite(loss))
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        with torch.no_grad():net.correction.copy_((net.call_utility+net.correction).clamp(-1,1)-net.call_utility)
    assert best is not None
    shutil.copy2(OUT/f'M_step_{best["step"]}.pt',OUT/'refitted_M.pt')
    assert sha(SOURCE)==sha(OUT/'original_M.pt'),'Original M changed'
    result=dict(selected_step=best['step'],selected=best,baseline=curves[0],
        fresh_train=len(data.train),fresh_valid=len(data.valid),replay_rows=len(oldrows),
        frontier_train=len(query.train),frontier_valid=len(query.valid),replay_audit=audit,
        source_sha256=sha(SOURCE),refit_sha256=sha(OUT/'refitted_M.pt'),
        improves_heldout=best['selection_error']<curves[0]['selection_error'],
        seconds=time.perf_counter()-began)
    atomic(OUT/'fit_complete.json',result);event(stage='matrix_refit_complete',**result)


def build(arm,updates=4096,smoke=False):
    import torch
    from scripts.pbs_large_choice import LargeChoiceEngine
    from scripts.pbs_large_tree import LargeTree
    from scripts.pbs_large_choice_export import export_large_engine
    from scripts.pbs_sog_committed import save_plan
    from scripts.run_pbs_large_overnight import opening_telemetry
    from scripts.run_pbs_five_search import clean
    prepare()
    source=OUT/('refitted_M.pt' if arm=='refit' else 'original_M.pt')
    folder=OUT/('smoke_'+arm if smoke else arm)/f'opening_{updates}'
    ident=dict(recipe=read(OUT/'manifest.json'),arm=arm,updates=updates,matrix_sha256=sha(source))
    if (folder/'complete.json').exists():
        assert read(folder/'complete.json')['identity']==ident
        event(stage='opening_reused',arm=arm,updates=updates);return
    if shutil.disk_usage(OUT).free < (4 if smoke else 6)*2**30:
        raise RuntimeError('Insufficient space for one verified export; existing artifacts preserved')
    with torch.no_grad():
        d,t,c,net=setup(source)
        ext=read(OUT/'topology.json')['extensions']
        event(stage='constructing_fixed_teacher_tree',arm=arm,updates=updates)
        tree=LargeTree(t.shape[-1],-1,0,d.device,4,ext)
        e=LargeChoiceEngine(tree,d,t,net=net,graph=True);e.leaf_rows=65536
        x=d.new_full((1,len(d)),1/len(d));e.compile(x,x)
        started=time.perf_counter()
        while int(e.counter)<updates:
            e.advance(min(128,updates-int(e.counter)));torch.cuda.synchronize()
            n=int(e.counter);elapsed=time.perf_counter()-started
            row=dict(arm=arm,update=n,target=updates,seconds=elapsed,
                seconds_per_update=elapsed/n,edges=tree.e,**opening_telemetry(e))
            with (OUT/f'opening_curve_{arm}.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            event(stage='opening_cfr',**row)
        event(stage='exporting_refit_policy',arm=arm,updates=updates)
        plan=export_large_engine(e,0,dict(updates=updates,edges=tree.e,arm=arm,
            matrix_sha256=sha(source),seconds=time.perf_counter()-started))
        del e,tree;clean()
        receipt=save_plan(folder,plan,ident)
        event(stage='opening_saved_and_verified',arm=arm,updates=updates,
            compressed_bytes=sum(v['compressed_bytes'] for v in receipt['arrays'].values()))


def score(arm,games):
    """Reuse the unchanged production scorer, with explicit isolated identities."""
    from scripts import run_pbs_large_overnight as scorer
    from scripts import run_pbs_five_search as source
    prepare()
    source.SOURCE=OUT/('refitted_M.pt' if arm=='refit' else 'original_M.pt')
    folder=OUT/arm
    saved=read(folder/'opening_4096/complete.json')
    assert saved and saved['identity']['matrix_sha256']==sha(source.SOURCE)
    scorer.OUT=folder
    scorer.manifest=lambda:saved['identity']['recipe']
    scorer.plan_identity=lambda m,u:saved['identity'] if u==4096 else None
    def log(**row):event(arm=arm,**row)
    scorer.event=log
    scorer.score(4096,games=games)


def supervise():
    import fcntl
    prepare()
    lock=(OUT/'owner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    atomic(OUT/'owner.json',dict(pid=os.getpid(),utc=utc()))
    def child(args,label):
        event(stage='starting_worker',task=label)
        with (OUT/f'{label}.log').open('a') as f:
            p=subprocess.Popen([sys.executable,'-u','-m','scripts.run_pbs_m_refit',*args],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f)
        atomic(OUT/'worker.json',dict(pid=p.pid,task=label,utc=utc()))
        code=p.wait()
        if code:raise RuntimeError(f'{label} failed, exit {code}; completed progress retained')
    child(['--extract'],'extract')
    child(['--frontier'],'frontier')
    child(['--fit'],'fit')
    # Full-size construction is already validated; build the refit first.
    child(['--build','refit'],'build_refit')
    child(['--score','refit','--games','4'],'score_refit_smoke')
    child(['--build','control'],'build_control')
    for games in (16,64,128,256):
        for arm in ('refit','control'):
            atomic(OUT/'queue.json',dict(stage='evaluating',arm=arm,games_per_panel=games,
                prefixes=[0,1,2],remaining_targets=[n for n in (16,64,128,256) if n>=games],utc=utc()))
            child(['--score',arm,'--games',str(games)],f'score_{arm}')
    event(stage='complete',note='Both policies scored at 256/seat/prefix. Old evaluation remains paused.')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--extract',action='store_true');p.add_argument('--fit',action='store_true')
    p.add_argument('--frontier',action='store_true')
    p.add_argument('--build',choices=['refit','control']);p.add_argument('--score',choices=['refit','control'])
    p.add_argument('--games',type=int,default=16);p.add_argument('--launch',action='store_true')
    a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if a.launch:
        prepare()
        with (OUT/'queue.log').open('a') as f:
            proc=subprocess.Popen([sys.executable,'-u','-m','scripts.run_pbs_m_refit'],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
        atomic(OUT/'launch.json',dict(pid=proc.pid,utc=utc()));print(proc.pid)
    elif a.extract:extract()
    elif a.frontier:frontier()
    elif a.fit:fit()
    elif a.build:build(a.build)
    elif a.score:score(a.score,a.games)
    else:supervise()


if __name__=='__main__':
    try:main()
    except BaseException:
        event(stage='failed',error=traceback.format_exc());raise
