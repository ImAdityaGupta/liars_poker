"""Direct restart images of the already-compressed streamed CFR state.

No re-quantisation, GPU work, or second full RAM copy. During an asynchronous
save, a frame must reach the file before training may overwrite/relocate it.
RegretStore and ChildPages enforce that rule; slab compaction waits for the
whole write. An interrupted generation never replaces the previous manifest.
"""
import copy
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import threading
import time
import torch


def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def fsync_dir(path):
    if os.name!='nt':
        fd=os.open(path,os.O_RDONLY)
        try:os.fsync(fd)
        finally:os.close(fd)


def durable_json(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w') as f:
        json.dump(value,f,separators=(',',':'),allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path);fsync_dir(path.parent)


def key_tuple(key):return tuple(key_tuple(v) for v in key) if isinstance(key,list) else key


def checkpoint_free_space(folder,required,*,rotation=False,progress=None,wait_seconds=30):
    """Some container filesystems report freed large files a little late.

    Retry the accounting after our own completed rotation; never relax the
    actual capacity requirement or remove any additional checkpoint.
    """
    deadline=time.monotonic()+(wait_seconds if rotation else 0)
    reported=False
    while True:
        free=shutil.disk_usage(folder).free
        if free>=required:return free
        if time.monotonic()>=deadline:
            raise OSError(f'Two-slot checkpoint policy needs {required/2**30:.1f} GiB free; only {free/2**30:.1f}')
        if not reported and progress:
            progress(stage='checkpoint_waiting_for_reclaimed_space',free_gib=free/2**30,required_gib=required/2**30)
            reported=True
        time.sleep(1)


def numerical_layout(stream):
    """Reject a restart with a different partition or arithmetic recipe."""
    return dict(hands=len(stream.d),claims=stream.truth.shape[-1],
        plans=[dict(second=p['second'],batch=p['batch'],edges=list(p['edges'])) for p in stream.plans],
        precision=stream.codec.precision,algorithm=stream.codec.algorithm,
        flags={name:getattr(stream,name) for name in (
            'fast_storage','fast_readonly','fast_cf','global_batch','stable_children','merge_children','fast_calls')},
        fused_pack=stream.codec.fused_pack,fused_normalize=stream.codec.fused_normalize,
        raw_children=stream.store.raw_children,raw_limit=stream.store.raw_limit,
        matmul_precision=torch.get_float32_matmul_precision())


class DirectCheckpoint:
    def __init__(self,folder,*,identity=None,progress=None,chunk_bytes=16*2**20):
        self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True)
        self.identity=json.loads(json.dumps(identity)) if identity is not None else None
        self.progress=progress;self.chunk_bytes=chunk_bytes
        self.pending={};self.thread=None;self.error=None;self.result=None
        self.store=None;self.stall_seconds=0.

    def wait_key(self,key):
        done=self.pending.get(key)
        if done is not None and not done.is_set():
            start=time.perf_counter();done.wait();self.stall_seconds+=time.perf_counter()-start
        if self.error is not None:raise RuntimeError('Direct checkpoint failed; prior generation retained') from self.error

    def wait(self):
        if self.thread is not None:self.thread.join()
        if self.error is not None:raise RuntimeError('Direct checkpoint failed; prior generation retained') from self.error
        return self.result

    def clean_incomplete(self):
        """Under the run's writer lock, reclaim only our unpublished images."""
        pointer_path=self.folder/'LATEST.json'
        keep=set()
        if pointer_path.exists():
            self.latest();pointer=json.loads(pointer_path.read_text())
            keep.add(pointer['generation'])
            if pointer.get('previous'):keep.add(pointer['previous']['generation'])
        for path in self.folder.glob('update_*'):
            if path.is_dir() and re.fullmatch(r'update_\d+_\d+',path.name) and path.name not in keep:
                if path.resolve().parent!=self.folder.resolve():raise ValueError('Unsafe incomplete checkpoint path')
                shutil.rmtree(path)

    @torch.no_grad()
    def start(self,stream,writer=None,*,asynchronous=True,extra=None):
        self.wait()
        self.clean_incomplete()
        if writer is not None and stream.iteration!=writer.count:raise ValueError('Checkpoint requires a committed update boundary')
        if stream.store.pair_backend is not None:raise ValueError('Paired codec checkpoints not enabled')
        average=getattr(stream,'online_average',None)
        if average is not None and asynchronous:
            raise ValueError('Full average checkpoints currently require synchronous publication')
        torch.cuda.synchronize()
        self.store=stream.store
        rows=list(self.store.frames.items())
        # Mirror the next global half-pass: selected children first, parents next.
        if stream.global_manager is not None:
            order=[g['key'] for _,_,_,bundle in stream.global_manager.bundles for g in bundle]
            order+=list(range(len(stream.plans)))
            positions={key:i for i,key in enumerate(order)}
            rows.sort(key=lambda kv:positions.get(kv[0],len(positions)))
        else:rows.sort(key=lambda kv:(isinstance(kv[0],int),repr(kv[0])))
        if average is not None:
            if average.start+average.count!=stream.iteration:raise ValueError('Incomplete online average update')
            rows.extend((('online_average',*key),{'sum':frame}) for key,frame in average.frames.items())
        for _,frames in rows:
            for frame in frames.values():
                if frame is not None and frame.payload.is_cuda:raise ValueError('Checkpoint expects the host compressed state')
        upper={name:[z.detach().to('cpu',copy=True) for z in getattr(stream.top,name)] for name in ('reg','sums','p','value_sum')}
        upper['counter']=stream.top.counter.detach().to('cpu',copy=True)
        state=dict(upper=upper,early=None if stream.early is None else stream.early.host.detach().to('cpu',copy=True),
                   iteration=stream.iteration,stage_start=stream.stage_start,
                   growth=copy.deepcopy(writer.manifest.get('growth',[])) if writer is not None else copy.deepcopy(getattr(stream,'checkpoint_growth',[])),
                   roots=[z.detach().to('cpu',copy=True) for z in stream.roots],
                   child_prob=None if stream.global_manager is None else stream.global_manager.prob.detach().to('cpu',copy=True),
                   online_average=None if average is None else average.metadata())
        manifest=copy.deepcopy(writer.disk_manifest()) if writer is not None else None
        payload_bytes=sum(z.numel()*z.element_size() for _,fs in rows for v in fs.values() if v is not None for z in (v.payload,v.scale) if z is not None)
        # Two image slots suffice: keep the current complete generation while
        # replacing the older backup. No third full image is required.
        pointer_path=self.folder/'LATEST.json'
        rotated=False
        if pointer_path.exists():
            self.latest()
            pointer=json.loads(pointer_path.read_text());older=pointer.get('previous')
            if older:
                candidate=(self.folder/older['generation']).resolve()
                if candidate.parent!=self.folder.resolve() or not candidate.name.startswith('update_'):raise ValueError('Unsafe retention path')
                pointer['previous']=None;durable_json(pointer_path,pointer)
                shutil.rmtree(candidate)
                rotated=True
        required=payload_bytes*(1 if pointer_path.exists() else 2)+2*2**30
        checkpoint_free_space(self.folder,required,rotation=rotated,progress=self.progress)
        self.pending={key:threading.Event() for key,_ in rows};self.error=None;self.result=None;self.stall_seconds=0.
        self.store.checkpoint=self
        if self.store.codec.pool:self.store.codec.pool.before_compact=self.wait
        details=dict(extra or {});details['numerical_layout']=numerical_layout(stream)
        if average is not None and hasattr(stream,'frozen_environment'):
            path=Path(stream.frozen_environment).resolve()
            details['frozen_environment']=dict(path=str(path),sha256=digest(path))
        self.thread=threading.Thread(target=self._write,args=(rows,state,manifest,details),daemon=False)
        self.thread.start()
        if not asynchronous:return self.wait()
        return dict(stage='checkpoint_started',iteration=stream.iteration,payload_bytes=payload_bytes)

    def _write_tensor(self,f,z):
        raw=memoryview(z.detach().numpy()).cast('B');start=f.tell();h=hashlib.sha256()
        for i in range(0,len(raw),self.chunk_bytes):
            part=raw[i:i+self.chunk_bytes];h.update(part)
            while part:
                n=f.write(part)
                if not n:raise OSError('Short checkpoint write')
                part=part[n:]
            # Bound dirty page-cache RAM on the 171 GiB production host.
            # The regret slabs are pinned, so letting tens of GiB of dirty
            # filesystem cache accumulate can otherwise cause host pressure.
            if f.tell()-self._synced>=2**30:
                os.fsync(f.fileno())
                if hasattr(os,'posix_fadvise'):
                    os.posix_fadvise(f.fileno(),self._synced,f.tell()-self._synced,os.POSIX_FADV_DONTNEED)
                self._synced=f.tell()
        return dict(offset=start,bytes=len(raw),shape=list(z.shape),dtype=str(z.dtype).split('.')[-1],sha256=h.hexdigest())

    def _write(self,rows,state,trace_manifest,extra):
        begin=time.perf_counter();iteration=state['iteration'];folder=self.folder/f'update_{iteration:08d}_{time.time_ns()}'
        try:
            if folder.exists():raise FileExistsError(f'Checkpoint generation already exists: {folder}')
            folder.mkdir();items=[]
            self._synced=0
            last_progress=begin
            with (folder/'frames.bin').open('wb',buffering=0) as f:
                for index,(key,frames) in enumerate(rows):
                    entry=dict(key=key,arrays={})
                    for name,v in frames.items():
                        entry['arrays'][name]=None if v is None else dict(
                            payload=self._write_tensor(f,v.payload),scale=None if v.scale is None else self._write_tensor(f,v.scale),
                            numel=v.numel,shape=list(v.shape),precision=v.precision,raw12=v.raw12,split12=v.split12)
                    items.append(entry);self.pending[key].set()
                    if self.progress and time.perf_counter()-last_progress>10:
                        last_progress=time.perf_counter()
                        self.progress(stage='checkpoint_writing',iteration=iteration,frames=index+1,
                                      total_frames=len(rows),gib=f.tell()/2**30,seconds=last_progress-begin)
                f.flush();os.fsync(f.fileno());size=f.tell()
                if hasattr(os,'posix_fadvise'):os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
            with (folder/'solver.pt').open('wb') as f:
                torch.save(state,f);f.flush();os.fsync(f.fileno())
            environment=None
            if extra.get('frozen_environment'):
                env=extra['frozen_environment'];path=Path(env['path'])
                if digest(path)!=env['sha256']:raise ValueError('Frozen environment changed during checkpoint')
                os.link(path,folder/'environment.pt')
                environment=dict(file='environment.pt',sha256=env['sha256'])
            am=state.get('online_average')
            metadata=dict(version=1,identity=self.identity,iteration=iteration,frames_bytes=size,frames=items,
                          solver_sha256=digest(folder/'solver.pt'),trace_manifest=trace_manifest,extra=extra)
            if am is not None:
                metadata['policy']=dict(format='sparse_online_average_v1',complete=am['count']>0,
                    average_start=am['start'],average_updates=am['count'],requires_replay=False,
                    later_recipe=dict(gadget_alpha=.5,updates=1024,extra_edges=65536,
                                      growth_passes=4,selection_updates=16,max_depth=8,terminal_cutoff=10))
                metadata['environment']=environment
            durable_json(folder/'manifest.json',metadata)
            latest=self.folder/'LATEST.json'
            old=json.loads(latest.read_text()) if latest.exists() else None
            pointer=dict(generation=folder.name,manifest_sha256=digest(folder/'manifest.json'),
                         previous=None if old is None else dict(generation=old['generation'],manifest_sha256=old['manifest_sha256']))
            durable_json(latest,pointer)
            # Retain the newly published image and the previous complete image.
            # Delete only a generation this manager previously published.
            obsolete=old.get('previous') if old else None
            if obsolete:
                candidate=(self.folder/obsolete['generation']).resolve()
                if candidate.parent!=self.folder.resolve() or not candidate.name.startswith('update_'):raise ValueError('Unsafe checkpoint retention path')
                shutil.rmtree(candidate)
            self.result=dict(stage='checkpoint_complete',iteration=iteration,bytes=size,
                             seconds=time.perf_counter()-begin,stall_seconds=self.stall_seconds,generation=str(folder))
            if self.progress:self.progress(**self.result)
        except BaseException as exc:
            self.error=exc
        finally:
            for done in self.pending.values():done.set()

    def latest(self):
        pointer=json.loads((self.folder/'LATEST.json').read_text())
        path=self.folder/pointer['generation']
        if path.resolve().parent!=self.folder.resolve():raise ValueError('Checkpoint path outside root')
        if digest(path/'manifest.json')!=pointer['manifest_sha256']:raise ValueError('Corrupt checkpoint manifest')
        metadata=json.loads((path/'manifest.json').read_text())
        if metadata['version']!=1 or metadata['identity']!=self.identity:raise ValueError('Checkpoint identity/version mismatch')
        if (path/'frames.bin').stat().st_size!=metadata['frames_bytes']:raise ValueError('Truncated checkpoint frames')
        if digest(path/'solver.pt')!=metadata['solver_sha256']:raise ValueError('Corrupt solver metadata')
        return path,metadata

    def _read_tensor(self,f,spec,pool):
        dtype=getattr(torch,spec['dtype']);count=1
        for n in spec['shape']:count*=n
        z,slot=pool.allocate(count,dtype) if pool is not None else (torch.empty(count,dtype=dtype),None)
        raw=memoryview(z.numpy()).cast('B')
        if len(raw)!=spec['bytes']:raise ValueError('Tensor byte count mismatch')
        f.seek(spec['offset']);h=hashlib.sha256()
        for i in range(0,len(raw),self.chunk_bytes):
            part=raw[i:i+self.chunk_bytes];at=0
            while at<len(part):
                n=f.readinto(part[at:])
                if not n:raise ValueError('Truncated checkpoint tensor')
                at+=n
            h.update(part)
            # Drop already-consumed clean cache while filling pinned slabs;
            # a fast disk must not leave tens of GiB cached for ten seconds.
            if f.tell()-getattr(self,'_read_advised',0)>=2**30:
                begin=getattr(self,'_read_advised',0)
                if hasattr(os,'posix_fadvise'):
                    os.posix_fadvise(f.fileno(),begin,f.tell()-begin,os.POSIX_FADV_DONTNEED)
                self._read_advised=f.tell()
        if h.hexdigest()!=spec['sha256']:raise ValueError('Corrupt checkpoint tensor')
        return z.view(spec['shape']),slot

    @torch.no_grad()
    def restore(self,stream):
        if stream.iteration or stream.store.frames:raise ValueError('Restore requires a fresh solver')
        start=time.perf_counter();folder,meta=self.latest()
        recorded=meta.get('extra',{}).get('numerical_layout')
        if recorded is not None:recorded['flags'].setdefault('fast_calls',False)
        if recorded is not None and recorded!=numerical_layout(stream):
            raise ValueError('Checkpoint numerical/layout flags differ from this solver')
        state=torch.load(folder/'solver.pt',map_location='cpu',weights_only=False)
        if state['iteration']!=meta['iteration']:raise ValueError('Checkpoint iteration mismatch')
        for a,b in zip(stream.roots,state['roots']):
            if not torch.equal(a.cpu(),b):raise ValueError('Checkpoint root reaches differ')
        # Caller creates the same solver layout/flags. Recreate topology only.
        for growth in state['growth']:
            stream.iteration=growth['iteration'];stream.grow(growth['expansions'])
        stream.iteration=state['iteration'];stream.stage_start=state['stage_start']
        am=state.get('online_average')
        if am is not None:
            if am['version']!=1:raise ValueError('Unknown online average version')
            stream.start_online_average(chunk=am['chunk'],algorithm=am['algorithm'],max_gib=getattr(stream,'average_max_gib',60))
            average=stream.online_average;average.start=am['start'];average.count=am['count']
            average.shapes={key_tuple(r['key']):r['arrays'] for r in am['shapes']}
            average.children=am.get('children',{})
            stream.top.average_counter.fill_(average.count)
        for name in ('reg','sums','p','value_sum'):
            for a,b in zip(getattr(stream.top,name),state['upper'][name]):a.copy_(b)
        stream.top.counter.copy_(state['upper']['counter'])
        if (stream.early is None)!=(state['early'] is None):raise ValueError('Checkpoint average layout differs')
        if stream.early is not None:stream.early.host.copy_(state['early'])
        from scripts.pbs_gpu_state import RegretFrame
        pool=stream.store.codec.pool
        self._read_advised=0
        last_progress=start
        with (folder/'frames.bin').open('rb',buffering=0) as f:
            for index,entry in enumerate(meta['frames']):
                key=key_tuple(entry['key']);row={}
                is_average=isinstance(key,tuple) and key[0]=='online_average'
                target_pool=stream.online_average.sparse.codec.pool if is_average else pool
                for name,v in entry['arrays'].items():
                    if v is None:row[name]=None;continue
                    payload,ps=self._read_tensor(f,v['payload'],target_pool);scale=ss=None
                    if v['scale'] is not None:scale,ss=self._read_tensor(f,v['scale'],target_pool)
                    row[name]=RegretFrame(payload,scale,v['numel'],tuple(v['shape']),v['precision'],ps,ss,v['raw12'],v['split12'])
                if is_average:stream.online_average.frames[key[1:]]=row['sum']
                else:
                    stream.store.frames[key]=row;stream.store.bytes+=sum(z.bytes for z in row.values() if z is not None)
                if stream.store.bytes>stream.store.max_bytes:raise MemoryError('Restored state exceeds host guard')
                if time.perf_counter()-last_progress>10:
                    last_progress=time.perf_counter()
                    if self.progress:self.progress(stage='checkpoint_reading',iteration=stream.iteration,
                        frames=index+1,total_frames=len(meta['frames']),gib=stream.store.bytes/2**30,seconds=last_progress-start)
        stream._restored_child_prob=state['child_prob']
        return dict(stage='checkpoint_restored',iteration=stream.iteration,seconds=time.perf_counter()-start,
                    bytes=meta['frames_bytes'],trace_manifest=meta['trace_manifest'])
