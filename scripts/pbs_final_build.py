"""Persistent 3.12M-edge final opening; exact GPU arithmetic, lossless state."""
import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
import gc
import io
import shutil
import time
from types import SimpleNamespace
import torch
import zstandard as zstd
from scripts.pbs_continuation_study import OUT,read,atomic,sha,event,clean
from scripts.pbs_final_study import FINAL,identity,recipe
from scripts.run_pbs_continuation_policy import load
from scripts.pbs_final_engine import HostAverageGameEngine
from scripts.pbs_large_choice import LargeChoiceEngine
from scripts.pbs_large_tree import LargeTree
from scripts.pbs_large_growth import transfer_large
from scripts.pbs_large_choice_export import release_for_selection,frontier_distributions_bounded,export_large_engine
from scripts.pbs_continuation_game_engine import export_game_engine
from scripts.pbs_deviation_allocation import choose_expansions
from scripts.pbs_sog_committed import save_plan

def compact_tree(tree):
    return SimpleNamespace(masks=tree.masks,decision_nodes=[z.cpu() for z in tree.decision_nodes],
        local=tree.local.cpu(),offsets=tree.offsets.cpu(),degrees=tree.degrees.cpu())

@torch.no_grad()
def release(e,game):
    if not game:
        old=release_for_selection(e);old.tree=compact_tree(old.tree);return old
    e.close();old=SimpleNamespace(tree=compact_tree(e.tree),reg=[z.cpu() for z in e.reg],
        gadget_reg=e.gadget_reg.cpu().clone(),gadget_p=e.gadget_p.cpu().clone())
    e.reg.clear();e.p.clear();e.choice_reg=None;e.response_reg=None
    p=e.average();e.sums.clear();e.average=lambda:p
    return old

@torch.no_grad()
def distributions(e,game):
    if not game:return frontier_distributions_bounded(e)
    # Both players have latent continuation choices, so BOTH BRs optimize them.
    leaves=e.leaves
    e.leaves=lambda *a,**kw:leaves(*a,**{**kw,'best_response':True})
    try:return frontier_distributions_bounded(e)
    finally:e.leaves=leaves

def checkpoint(path,state):
    """Atomic compressed checkpoint, with a bounded temporary-file budget."""
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    # Preserve room for the final playable export even when two rolling
    # checkpoints cannot coexist. Keep the previous checkpoint on failure.
    limit=shutil.disk_usage(path.parent).free-8*2**30
    class Writer:
        def __init__(self,f):self.f=f;self.size=0
        def write(self,b):
            if self.size+len(b)>limit:raise OSError('final checkpoint space budget')
            n=self.f.write(b);self.size+=n;return n
        def flush(self):self.f.flush()
    try:
        with tmp.open('wb') as f:
            with zstd.ZstdCompressor(level=1,threads=4).stream_writer(Writer(f),closefd=False) as w:torch.save(state,w)
        checksum=sha(tmp);tmp.replace(path)
        atomic(path.with_suffix('.json'),dict(identity=state['identity'],sha256=checksum,stage=state['stage'],counter=state.get('counter',0),bytes=path.stat().st_size))
        return True
    except OSError as exc:
        if tmp.exists():tmp.unlink()
        if 'space budget' not in str(exc):raise
        event(stage='checkpoint_space_budget',retained_previous=path.exists(),counter=state.get('counter',0));return False

def restore_file(path,ident):
    meta=read(path.with_suffix('.json'))
    if not path.exists():return None
    assert meta.get('identity')==ident and sha(path)==meta.get('sha256'),'Checkpoint identity/checksum mismatch'
    with path.open('rb') as f:
        with zstd.ZstdDecompressor().stream_reader(f) as r:buffer=io.BytesIO(r.read())
    state=torch.load(buffer,map_location='cpu',weights_only=False);assert state['identity']==ident;return state

@torch.no_grad()
def engine_state(e,ident,ext,stage,used,stages):
    torch.cuda.synchronize()
    out=dict(identity=ident,extensions=ext,stage=stage,used=used,stages=stages,counter=int(e.counter),
        reg=[z.cpu() for z in e.reg],p=[z.cpu() for z in e.p],sums=[z.cpu() for z in e.sums],choice_reg=e.choice_reg.cpu(),
        gadget_reg=e.gadget_reg.cpu(),gadget_p=e.gadget_p.cpu(),gadget_sum=e.gadget_sum.cpu(),
        value_sum=[z.cpu() for z in e.value_sum])
    if isinstance(e,HostAverageGameEngine):out.update(response_reg=e.response_reg.cpu(),host_sums=e.host_sums)
    else:out['choice_sum']=e.choice_sum.cpu()
    return out

@torch.no_grad()
def restore_engine(e,s):
    for name in ('reg','p','sums','value_sum'):
        for a,b in zip(getattr(e,name),s[name]):a.copy_(b)
    for name in ('choice_reg','gadget_reg','gadget_p','gadget_sum'):getattr(e,name).copy_(s[name])
    if isinstance(e,HostAverageGameEngine):
        e.response_reg.copy_(s['response_reg'])
        for aa,bb in zip(e.host_sums,s['host_sums']):
            for a,b in zip(aa,bb):a.copy_(b)
    else:e.choice_sum.copy_(s['choice_sum'])
    e.counter.fill_(s['counter'])
    # Retain the actual normalized rows. Re-normalizing regrets can perturb
    # near-tied latent choices after resume despite tiny initial differences.

@torch.no_grad()
def build():
    ident=identity();folder=FINAL/'opening';prior=read(folder/'complete.json')
    if prior:assert prior['identity']==ident;event(stage='final_opening_reused');return
    arm=ident['arm'];game=arm=='game';d,t,c,net,_=load(arm,512)
    cfg=recipe()['opening'];path=FINAL/'construction.pt.zst';state=restore_file(path,ident)
    ext=state['extensions'] if state else [];used=state['used'] if state else 0;stages=state['stages'] if state else []
    start_stage=state['stage'] if state else 0;old=None;x=d.new_full((1,len(d)),1/len(d));started=time.perf_counter()
    for stage in range(start_stage,cfg['stages']+1):
        event(stage='final_tree_build',growth_stage=stage,growth_stages=cfg['stages'],extra_edges=used,arm=arm)
        tree=LargeTree(t.shape[-1],-1,0,d.device,4,ext)
        e=(HostAverageGameEngine if game else LargeChoiceEngine)(tree,d,t,net=net,graph=True)
        e.leaf_rows=16384 if game else 65536;e.compile(x,x)
        if state:
            if state.get('growth_only'):transfer_large(state['old'],e)
            else:restore_engine(e,state)
            del state;state=None;clean()
        if old is not None:transfer_large(old,e);del old;old=None;clean()
        target=cfg['selection_updates'] if stage<cfg['stages'] else cfg['updates']
        while int(e.counter)<target:
            e.advance(min(128,target-int(e.counter)));torch.cuda.synchronize()
            from scripts.run_pbs_large_overnight import opening_telemetry
            report=dict(stage='final_opening_cfr',growth_stage=stage,growth_stages=cfg['stages'],update=int(e.counter),updates=target,
                edges=tree.e,arm=arm,seconds=time.perf_counter()-started,**opening_telemetry(e))
            event(**report)
            with (FINAL/'opening_curve.jsonl').open('a') as f:
                import json
                f.write(json.dumps(report)+'\n')
            if stage==cfg['stages'] and int(e.counter)%2048==0 and int(e.counter)<target:
                event(stage='final_checkpoint',update=int(e.counter))
                saved=engine_state(e,ident,ext,stage,used,stages);checkpoint(path,saved);del saved;clean()
        if stage==cfg['stages']:break
        old=release(e,game);clean();scores=distributions(e,game)
        new,cost,detail=choose_expansions(tree,scores,cfg['extra_edges']*(stage+1)//cfg['stages']-used,max_depth=cfg['max_depth'])
        ext.extend(new);used+=cost;stages.append(dict(stage=stage,edges=tree.e,added=cost,**{k:v for k,v in detail.items() if k!='added'}))
        atomic(FINAL/'growth.json',dict(stage=stage,used=used,stages=stages))
        del e,tree,scores;clean()
        if (stage+1)%4==0:
            checkpoint(path,dict(identity=ident,extensions=ext,stage=stage+1,used=used,stages=stages,growth_only=True,old=old))
    event(stage='final_opening_export',edges=tree.e,updates=int(e.counter))
    metrics=dict(edges=tree.e,updates=int(e.counter),stages=stages,seconds=time.perf_counter()-started,arm=arm,gadget_alpha=.5)
    plan=(export_game_engine if game else export_large_engine)(e,0,metrics)
    del e,tree;clean();receipt=save_plan(folder,plan,ident)
    # Construction scratch is intentionally retired only after verified export.
    if path.exists():path.unlink()
    atomic(FINAL/'build_complete.json',dict(passed=True,receipt=receipt,metrics=metrics))
    event(stage='final_opening_complete',edges=metrics['edges'],updates=metrics['updates'],
        seconds=metrics['seconds'],arm=arm,gadget_alpha=.5)

if __name__=='__main__':build()
