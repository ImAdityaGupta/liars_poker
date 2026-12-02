"""Compact, exact-average policy specification with a bounded page cache.

The trace and frozen game are authoritative. Cache eviction only removes
derived .page files from this publication's cache directory. First access to
a missing partition replays its original batch layout and rounding identities.
"""
from pathlib import Path
import gc
import json
import os
import shutil
import time
import torch
from scripts.pbs_six_common import atomic,sha
from scripts.pbs_upper_trace import UpperTrace,prefix_indices
from scripts.pbs_paged_policy import PagedOpening,save_page,claims
from scripts.pbs_stream_engine import partition_batches
from scripts.pbs_partition_reference import HalfPassEngine
from scripts.pbs_large_tree import LargeTree
from scripts.pbs_continuation_game_engine import ContinuationGameBank


@torch.no_grad()
def publish(stream,writer,folder,*,metrics=None,cache_gib=6):
    if getattr(stream,'online_average',None) is not None:
        raise ValueError('Full online averages publish through DirectCheckpoint, never historical trace replay')
    folder=Path(folder)
    if (folder/'policy.json').exists():raise ValueError('Refuse to overwrite a frozen policy publication')
    folder.mkdir(parents=True,exist_ok=True);(folder/'cache').mkdir(exist_ok=True)
    # A hard link does not duplicate a growing trace. The frozen manifest only
    # exposes its committed prefix. Transport can copy exactly that prefix.
    dest=folder/'upper.trace'
    if not dest.exists():os.link(writer.path,dest)
    shutil.copyfile(writer.folder/writer.manifest['checkpoint'],folder/'upper.pt.zst')
    frozen=writer.disk_manifest();frozen['checkpoint']='upper.pt.zst'
    for entry in frozen.get('growth',[]):
        if 'file' in entry:shutil.copyfile(writer.folder/entry['file'],folder/entry['file'])
    atomic(folder/'trace.json',frozen)
    environment=folder/'environment.pt'
    if hasattr(stream,'frozen_environment'):
        os.link(stream.frozen_environment,environment)
    else:
        contents=dict(d=stream.d.cpu(),truth=stream.truth.cpu(),experts=stream.net.experts.detach().cpu())
        if hasattr(stream,'hand_counts'):contents['hand_counts']=stream.hand_counts.cpu()
        torch.save(contents,environment)
    upper=save_page(folder/'upper.page',dict(p=stream.top.average()))
    manifest=dict(complete=True,format='trace_backed_average_v1',claims=stream.truth.shape[-1],
        metrics=metrics or {},root_own=[x.cpu().tolist() for x in stream.roots],upper=upper,pages={},children={},
        environment=dict(file=environment.name,sha256=sha(environment)),identity=writer.identity,
        precision=stream.precision,algorithm=stream.codec.algorithm,
        expanded=[v['history'] for g in writer.manifest.get('growth',[]) for v in g['expansions']],
        updates=writer.count,average_start=stream.stage_start,cache_gib=cache_gib,
        plans=[{k:v for k,v in plan.items() if k!='positions'} for plan in stream.plans])
    if stream.early is not None:manifest['early']=stream.early.export(folder)
    atomic(folder/'policy.json',manifest)
    return manifest


def selected_traces(writer,first,response):
    """Read one partition without creating a duplicate whole-trace transpose."""
    h=writer.record(0)[0][0].shape[-1]
    out=[torch.empty(writer.count,len(first),h,dtype=torch.float32) for _ in range(3)]
    for i in range(writer.count):
        row,_=writer.record(i)
        for dst,value in zip(out,(row[0][first],row[2][first],row[1][response])):dst[i].copy_(torch.from_numpy(value.copy()))
    return out


class TraceOpening(PagedOpening):
    def __init__(self,folder,max_cached_pages=2,progress=None):
        super().__init__(folder,max_cached_pages=max_cached_pages)
        if self.manifest.get('format')!='trace_backed_average_v1':raise ValueError('Not a trace-backed policy')
        self.progress=progress;self.journal_path=self.folder/'cache/materialized.json'
        self.journal=json.loads(self.journal_path.read_text()) if self.journal_path.exists() else dict(partitions={})
        self.by_prefix={int(h):pi for pi,p in enumerate(self.manifest['plans']) for h in p['histories']}
        self.expanded={int(h) for h in self.manifest.get('expanded',[])}
        self.refresh_pages()

    def has_extension(self,prefix):return prefix in self.expanded

    def refresh_pages(self):
        self.manifest['pages']={};self.manifest['children']={}
        for item in self.journal['partitions'].values():
            self.manifest['pages'].update(item['pages']);self.manifest['children'].update(item['children'])

    def prefix_index(self,history):
        cc=claims(history)
        if len(cc)<2:return None
        return self.by_prefix[(1<<cc[0])|(1<<cc[1])]

    def page(self,history):
        self.ensure(self.prefix_index(history));return super().page(history)

    def child(self,history):
        if history.bit_count()>=6:self.ensure(self.prefix_index(history))
        return super().child(history)

    def evict(self,keep=None,needed=0):
        limit=int(self.manifest['cache_gib']*2**30)
        def size():return sum(v['bytes'] for v in self.journal['partitions'].values())
        for key,item in sorted(list(self.journal['partitions'].items()),key=lambda kv:kv[1]['last_used']):
            if size()+needed<=limit:break
            if key==str(keep):continue
            files={v['file'] for name in ('pages','children') for v in item[name].values()}
            for name in files:
                target=(self.folder/name).resolve()
                if target.parent!=(self.folder/'cache').resolve() or target.suffix!='.page':raise ValueError('Invalid derived cache path')
                target.unlink(missing_ok=True)
            del self.journal['partitions'][key]
        self.cache.clear();self.refresh_pages();atomic(self.journal_path,self.journal)

    @torch.no_grad()
    def ensure(self,pi):
        if pi is None:return
        key=str(pi)
        if key in self.journal['partitions']:
            self.journal['partitions'][key]['last_used']=time.time();return
        plan=self.manifest['plans'][pi];h=len(self.manifest['root_own'][0][0])
        estimate=plan['batch']*(sum(plan['edges'])+2*plan['nodes'])*h*4
        self.evict(needed=min(int(self.manifest['cache_gib']*2**30),max(2**20,estimate)))
        if shutil.disk_usage(self.folder).free<3*2**30:raise RuntimeError('Need 3 GiB workspace to materialize this exact policy partition')
        started=time.perf_counter();meta=self.manifest['environment'];path=self.folder/meta['file']
        if sha(path)!=meta['sha256']:raise ValueError('Frozen continuation environment changed')
        env=torch.load(path,map_location='cuda',weights_only=True);d,truth=env['d'],env['truth']
        net=ContinuationGameBank(d,truth,env['experts']);net.requires_grad_(False)
        roots=[torch.tensor(z,device='cuda') for z in self.manifest['root_own']]
        writer=UpperTrace(self.folder,self.manifest['identity'])
        top=HalfPassEngine(LargeTree(self.k,-1,0,'cuda',2,[]),d,truth,net=net,graph=False)
        top.compile(*roots);writer.restore_top(top)
        plan=self.manifest['plans'][pi]
        first,response=prefix_indices(top,[plan])[0]
        traces=selected_traces(writer,first,response)
        from scripts.pbs_partition_replay import PartitionReplay
        from scripts.pbs_partition_export import export_partition
        r=PartitionReplay(d,truth,net,plan,pi,traces,roots,precision=self.manifest['precision'],
            algorithm=self.manifest['algorithm'],growth=writer.manifest.get('growth',[]),
            counters=writer.counters(),average_start=self.manifest['average_start'],progress=self.progress,
            child_kernels=writer.child_kernels()).advance()
        lookup={top.tree.masks[node]:i for i,node in enumerate(top.tree.boundary.cpu().tolist())}
        ii=torch.tensor([lookup[h] for h in plan['histories']],device=d.device)
        reach=top.reaches(top.average(),*roots)
        incoming=[z[:,top.tree.boundary[ii]].squeeze(0) for z in reach]
        result=export_partition(r,incoming,self.folder/'cache')
        pages={name:{**v,'file':'cache/'+v['file']} for name,v in result['pages'].items()}
        children={name:{**v,'file':'cache/'+v['file']} for name,v in result['children'].items()}
        sizes={v['file']:v['bytes'] for mapping in (pages,children) for v in mapping.values()}
        self.journal['partitions'][key]=dict(pages=pages,children=children,bytes=sum(sizes.values()),
            seconds=time.perf_counter()-started,last_used=time.time())
        atomic(self.journal_path,self.journal);self.refresh_pages()
        if self.progress:self.progress(stage='policy_partition_materialized',partition=pi,seconds=time.perf_counter()-started,bytes=sum(sizes.values()))
        del result,r,top,traces,env,net,d,truth;gc.collect();torch.cuda.empty_cache()
        self.evict(keep=pi)


def players(folder,*,opening=None,progress=None):
    """Load both complete policies from this publication alone, including G50 tails."""
    path=Path(folder)
    if opening is None and ((path/'restart/LATEST.json').exists() or (path/'LATEST.json').exists() or (path/'manifest.json').exists()):
        from scripts.pbs_checkpoint_policy import players as direct_players
        return direct_players(folder,progress=progress)
    from scripts.pbs_final_engine import FinalSearch
    from scripts.pbs_paged_policy import PagedPolicy
    opening=opening or TraceOpening(folder,progress=progress)
    meta=opening.manifest['environment'];path=opening.folder/meta['file']
    if sha(path)!=meta['sha256']:raise ValueError('Frozen continuation environment changed')
    env=torch.load(path,map_location='cuda',weights_only=True)
    d,t=env['d'],env['truth'];net=ContinuationGameBank(d,t,env['experts']);net.requires_grad_(False)
    cfg=opening.manifest.get('metrics',{}).get('later_recipe',{})
    search=FinalSearch(d,t,net,alpha=cfg.get('gadget_alpha',.5),updates=cfg.get('updates',1024),
        extra_edges=cfg.get('extra_edges',65536),passes=cfg.get('growth_passes',4),
        selection_updates=cfg.get('selection_updates',16),max_depth=cfg.get('max_depth',8),
        terminal_cutoff=cfg.get('terminal_cutoff',10),progress=progress)
    return d,t,net,[PagedPolicy(search,s,opening,max_blocks=32) for s in (0,1)]
