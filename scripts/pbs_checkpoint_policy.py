"""Play a saved full-tree average directly: no regret decoding or CFR replay.

Action queries read only compressed average chunks. A handoff bound is a small
best-response backup below its anchor, using the saved averaged real and latent
strategies. It does not perform another solve or approximate a saved policy.
"""
from collections import OrderedDict,defaultdict
from pathlib import Path
import json
import numpy as np
import torch
from scripts.pbs_direct_checkpoint import DirectCheckpoint,key_tuple,digest
from scripts.pbs_paged_policy import claims,rank,row_location
from scripts.pbs_regularized_gadget import RegularizedSummary
from scripts.pbs_sog import PolicyBlock


class CheckpointOpening:
    def __init__(self,folder,d,truth,net,*,cached_chunks=4):
        self.folder=Path(folder);self.d=d.detach().cpu();self.truth=truth.detach().cpu()
        self.experts=net.experts.detach().cpu();self.h=len(d);self.k=truth.shape[-1];self.history=0
        self.manifest=json.loads((self.folder/'manifest.json').read_text())
        if digest(self.folder/'solver.pt')!=self.manifest['solver_sha256']:raise ValueError('Corrupt policy metadata')
        saved=torch.load(self.folder/'solver.pt',map_location='cpu',weights_only=False)
        am=saved.get('online_average')
        if am is None or am['count']<1:raise ValueError('Checkpoint has no completed full-tree average')
        self.average_start=am['start'];self.average_count=am['count'];self.root_own=saved['roots']
        self.metrics=dict(updates=saved['iteration'],average_start=self.average_start,average_updates=self.average_count,
                          storage='direct_sparse_average',requires_replay=False)
        self.upper=saved['upper']['sums'];self.children=am.get('children',{})
        self.shapes={key_tuple(r['key']):r['arrays'] for r in am['shapes']}
        self.frames={}
        for entry in self.manifest['frames']:
            key=key_tuple(entry['key'])
            if isinstance(key,tuple) and key[0]=='online_average':self.frames[key[1:]]=entry['arrays']['sum']
        self.chunk=am['chunk'];self.algorithm=am['algorithm'];self.codec=None
        self.cache=OrderedDict();self.cached_chunks=cached_chunks;self.rows_cache=OrderedDict();self.summary_cache={}
        self.reader=DirectCheckpoint(self.folder.parent,identity=self.manifest['identity'])
        plans=self.manifest['extra']['numerical_layout']['plans'];next_first=defaultdict(int);self.prefix={}
        for pi,p in enumerate(plans):
            second=p['second'];first=next_first[second]
            for row in range(p['batch']):self.prefix[(1<<(first+row))|(1<<second)]=(pi,row,second)
            next_first[second]+=p['batch']
        self.read_bytes=0;self.read_chunks=0

    def read_chunk(self,key,name,begin):
        fk=(key,name,begin)
        if fk in self.cache:self.cache.move_to_end(fk);return self.cache[fk]
        shape=self.shapes[key][name];total=1
        for v in shape:total*=v
        n=min(self.chunk,total-begin);spec=self.frames.get(fk)
        if spec is None:out=torch.zeros(n)
        else:
            from scripts.pbs_gpu_state import RegretFrame
            from scripts.pbs_online_average import SparseFloatCodec
            if self.codec is None:self.codec=SparseFloatCodec(self.chunk,max_gib=1,algorithm=self.algorithm)
            with (self.folder/'frames.bin').open('rb',buffering=0) as f:
                payload,_=self.reader._read_tensor(f,spec['payload'],None)
            frame=RegretFrame(payload,None,spec['numel'],tuple(spec['shape']),'f32')
            out=self.codec.load(frame,n).cpu()
            self.read_bytes+=payload.numel();self.read_chunks+=1
        self.cache[fk]=out
        while len(self.cache)>self.cached_chunks:self.cache.popitem(last=False)
        return out

    def slice(self,key,name,start,count):
        pieces=[];end=start+count
        for begin in range(start//self.chunk*self.chunk,end,self.chunk):
            left=max(start,begin)-begin;right=min(end,begin+self.chunk)-begin
            if self.algorithm=='BITMAP':pieces.append(self.raw_slice(key,name,begin,left,right-left))
            else:
                z=self.read_chunk(key,name,begin);pieces.append(z[left:right])
        return pieces[0] if len(pieces)==1 else torch.cat(pieces)

    def raw_slice(self,key,name,begin,start,count):
        """CPU-only selective decoding: a policy query needs no CUDA context."""
        fk=(key,name,begin);spec=self.frames.get(fk)
        if spec is None:return torch.zeros(count)
        cachekey=('raw',*fk)
        if cachekey not in self.cache:
            with (self.folder/'frames.bin').open('rb',buffering=0) as f:
                payload,_=self.reader._read_tensor(f,spec['payload'],None)
            total=int(np.prod(self.shapes[key][name]));n=min(self.chunk,total-begin);blocks=(n+255)//256
            raw=payload.numpy().view(np.uint32);control=raw[:blocks]
            offsets=np.empty(blocks+1,dtype=np.int64);offsets[0]=0
            np.cumsum(control>>16,out=offsets[1:])
            if blocks+int(offsets[-1])!=len(raw):raise ValueError('Bad bitmap payload size')
            self.cache[cachekey]=(raw,control,offsets,blocks)
            self.read_bytes+=payload.numel();self.read_chunks+=1
        self.cache.move_to_end(cachekey)
        while len(self.cache)>self.cached_chunks:self.cache.popitem(last=False)
        raw,control,offsets,blocks=self.cache[cachekey]
        first=start//256;stop=(start+count+255)//256
        code=(control[first:stop,None]>>(2*np.arange(8,dtype=np.uint32)[None,:]))&3
        mixed=code==2;mr=np.cumsum(mixed,axis=1)-1;nm=mixed.sum(1)
        base=blocks+offsets[first:stop]
        # Empty-mask words must not read before the payload or beyond it.
        index=base[:,None]+mr;index=np.where(mixed,index,0)
        words=np.where(mixed,raw[index],np.where(code==1,np.uint32(0xffffffff),np.uint32(0)))
        present=((words[:,:,None]>>np.arange(32,dtype=np.uint32)[None,None,:])&1).reshape(-1,256).astype(bool)
        ranks=np.cumsum(present,axis=1)-1
        idx=base[:,None]+nm[:,None]+ranks;idx=np.where(present,idx,0)
        values=np.where(present,raw.view(np.float32)[idx],np.float32(0)).reshape(-1)
        offset=start-first*256
        return torch.from_numpy(values[offset:offset+count].copy())

    def location(self,history):
        cc=claims(history)
        if len(cc)>=6:
            prefix=sum(1<<c for c in cc[:6]);child=self.children.get(str(prefix))
            if child is not None:return key_tuple(child['key']),child['row'],child['last'],2
        if len(cc)<2:return None,0,-1,2
        pi,row,last=self.prefix[(1<<cc[0])|(1<<cc[1])]
        return pi,row,last,4

    def covers(self,history):
        if history.bit_length()==self.k:return True
        key,row,last,depth=self.location(history)
        return (history>>(last+1)).bit_count()<depth

    def rows(self,history):
        if history in self.rows_cache:
            self.rows_cache.move_to_end(history);return self.rows_cache[history]
        if not self.covers(history):raise ValueError('Query is beyond the saved opening frontier')
        if history.bit_length()==self.k:
            out=torch.zeros(self.h,self.k+1);out[:,0]=1;return out
        key,row,last,depth=self.location(history);mask=history>>(last+1)
        seat,start,columns=row_location(self.k,last,mask,depth)
        if key is None:z=self.upper[seat][row,start:start+len(columns)]
        else:
            width=self.shapes[key][f'reg{seat}'][1]
            z=self.slice(key,f'reg{seat}',(row*width+start)*self.h,len(columns)*self.h).reshape(len(columns),self.h)
        mass=z.sum(0);p=torch.where(mass[None]>0,z/mass.clamp_min(torch.finfo(torch.float32).tiny),1/len(columns))
        out=torch.zeros(self.h,self.k+1);out[:,columns]=p.T
        self.rows_cache[history]=out
        while len(self.rows_cache)>4096:self.rows_cache.popitem(last=False)
        return out

    def latent(self,history,name):
        key,row,last,depth=self.location(history);mask=history>>(last+1)
        if mask.bit_count()!=depth:raise ValueError('Latent query is not at the final saved frontier')
        # Uniform colex ordering puts all nonterminal frontier leaves first.
        leaves=self.shapes[key][name][0]//self.shapes[key]['reg0'][0]
        c=3 if name=='choice' else 2
        z=self.slice(key,name,((row*leaves+rank(mask))*c)*self.h,c*self.h).reshape(c,self.h)
        mass=z.sum(0);return torch.where(mass[None]>1e-30,z/mass.clamp_min(1e-30),1/c)

    def br_value(self,history,protected,own):
        """Counterfactual BR values per opponent hand below one handoff anchor."""
        actor=history.bit_count()%2;last=history.bit_length()-1;br=1-protected
        if not self.covers(history):
            m=self.experts[last]*self.d
            call=(1-2*self.truth[:,:,last])*self.d
            if br==actor:
                q=self.latent(history,'response')
                yc=own;yx=own*q[0];yy=own*q[1]
                return torch.stack((call@yc,m[0,0]@yx+m[0,1]@yy,m[1,0]@yx+m[1,1]@yy)).max(0).values
            pa=self.latent(history,'choice');xc=own*pa[0];xa=own*pa[1];xb=own*pa[2]
            return -(xc@call)+torch.stack((-(xa@m[0,0]+xb@m[1,0]),-(xa@m[0,1]+xb@m[1,1]))).max(0).values
        p=self.rows(history);results=[]
        columns=([0] if last>=0 else [])+list(range(last+2,self.k+1))
        for action in columns:
            reached=own*p[:,action] if actor==protected else own
            if action==0:
                payoff=(1-2*self.truth[:,:,last])*self.d
                value=(payoff@reached if protected==1 else reached@payoff)
                if actor!=br:value=-value
            else:value=self.br_value(history|(1<<(action-1)),protected,reached)
            results.append(value)
        stack=torch.stack(results)
        return stack.sum(0) if actor==protected else stack.max(0).values

    def summary(self,history,seat,device):
        cachekey=(history,seat)
        if cachekey not in self.summary_cache:
            reaches=[z[0].clone() for z in self.root_own];before=0
            for c in claims(history):
                actor=before.bit_count()%2;reaches[actor]*=self.rows(before)[:,c+1];before|=1<<c
            own=reaches[seat];other=reaches[1-seat]
            values=self.br_value(history,seat,own)
            mass=own@(self.d if seat==0 else self.d.T)
            bound=values/mass.clamp_min(1e-30)
            normalized=own/own.sum().clamp_min(1e-30);total=other.sum();fallback=bool(total<=1e-30)
            other=other/total if not fallback else torch.full_like(other,1/len(other))
            self.summary_cache[cachekey]=(normalized[None],bound[None],other[None],fallback)
        own,bound,other,fallback=self.summary_cache[cachekey]
        return RegularizedSummary(history,seat,own.to(device),bound.to(device),other.to(device),fallback)

    def block(self,seat):return CheckpointBlock(self,seat)

    @classmethod
    def load(cls,source,*,device='cpu',cached_chunks=4):
        """Load a run, restart directory, or one immutable checkpoint image."""
        source=Path(source)
        if (source/'restart/LATEST.json').exists():source=source/'restart'
        if (source/'LATEST.json').exists():
            pointer=json.loads((source/'LATEST.json').read_text());source=source/pointer['generation']
            if digest(source/'manifest.json')!=pointer['manifest_sha256']:raise ValueError('Corrupt policy manifest')
        meta=json.loads((source/'manifest.json').read_text());env=meta.get('environment')
        if env is None:raise ValueError('Checkpoint needs its frozen environment to be independently playable')
        path=source/env['file']
        if digest(path)!=env['sha256']:raise ValueError('Corrupt policy environment')
        data=torch.load(path,map_location=device,weights_only=True)
        from scripts.pbs_continuation_game_engine import ContinuationGameBank
        net=ContinuationGameBank(data['d'],data['truth'],data['experts'])
        return cls(source,data['d'],data['truth'],net,cached_chunks=cached_chunks)


class CheckpointBlock(PolicyBlock):
    def __init__(self,plan,seat):
        self.plan,self.seat=plan,seat;self.history=0;self.k=plan.k;self.metrics=plan.metrics

    def covers(self,history):return history.bit_count()%2==self.seat and self.plan.covers(history)
    def rows(self,history):
        if not self.covers(history):raise ValueError('Policy queried at wrong seat/frontier')
        return self.plan.rows(history)
    def summary(self,history,device):return self.plan.summary(history,self.seat,device)


def players(folder,*,progress=None):
    """Both seats: saved average through its frontier, unchanged G50 resolving later."""
    from scripts.pbs_continuation_game_engine import ContinuationGameBank
    from scripts.pbs_final_engine import FinalSearch
    from scripts.pbs_paged_policy import PagedPolicy
    opening=CheckpointOpening.load(folder)
    env=torch.load(opening.folder/opening.manifest['environment']['file'],map_location='cuda',weights_only=True)
    d,t=env['d'],env['truth'];net=ContinuationGameBank(d,t,env['experts']);net.requires_grad_(False)
    cfg=opening.manifest['policy']['later_recipe']
    search=FinalSearch(d,t,net,alpha=cfg['gadget_alpha'],updates=cfg['updates'],extra_edges=cfg['extra_edges'],
        passes=cfg['growth_passes'],selection_updates=cfg['selection_updates'],max_depth=cfg['max_depth'],
        terminal_cutoff=cfg['terminal_cutoff'],progress=progress)
    return d,t,net,[PagedPolicy(search,seat,opening,max_blocks=32) for seat in (0,1)]


def freeze(source,destination):
    """Copy only playable sums and their environment, excluding all regrets.

Bounded I/O; no CUDA, solving, trace replay, or giant in-memory archive. A
separate directory survives normal two-generation checkpoint rotation.
    """
    import copy,hashlib,os,shutil
    from scripts.pbs_direct_checkpoint import durable_json,fsync_dir
    source=Path(source);destination=Path(destination)
    if (source/'restart/LATEST.json').exists():source=source/'restart'
    if (source/'LATEST.json').exists():
        pointer=json.loads((source/'LATEST.json').read_text());source=source/pointer['generation']
        if digest(source/'manifest.json')!=pointer['manifest_sha256']:raise ValueError('Corrupt source manifest')
    meta=json.loads((source/'manifest.json').read_text())
    if not meta.get('policy',{}).get('complete'):raise ValueError('No complete averaged policy')
    entries=[copy.deepcopy(row) for row in meta['frames'] if isinstance(row['key'],list) and row['key'][0]=='online_average']
    size=sum(v['payload']['bytes'] for row in entries for v in row['arrays'].values() if v)
    if destination.exists():raise FileExistsError('Do not overwrite a frozen policy')
    if shutil.disk_usage(destination.parent).free<size+2**30:raise OSError('Insufficient space for playable-policy copy')
    destination.mkdir();at=0
    with (source/'frames.bin').open('rb') as src,(destination/'frames.bin').open('wb') as dst:
        for row in entries:
            for v in row['arrays'].values():
                if v is None:continue
                spec=v['payload'];src.seek(spec['offset']);left=spec['bytes'];h=hashlib.sha256()
                spec['offset']=at
                while left:
                    block=src.read(min(left,16*2**20))
                    if not block:raise ValueError('Truncated source average')
                    h.update(block);dst.write(block);left-=len(block);at+=len(block)
                if h.hexdigest()!=spec['sha256']:raise ValueError('Corrupt source average')
        dst.flush();os.fsync(dst.fileno())
    state=torch.load(source/'solver.pt',map_location='cpu',weights_only=False)
    slim=dict(iteration=state['iteration'],upper={'sums':state['upper']['sums']},
              roots=state['roots'],online_average=state['online_average'])
    with (destination/'solver.pt').open('wb') as f:torch.save(slim,f);f.flush();os.fsync(f.fileno())
    env=meta['environment']
    if digest(source/env['file'])!=env['sha256']:raise ValueError('Corrupt frozen environment')
    shutil.copyfile(source/env['file'],destination/env['file'])
    if digest(destination/env['file'])!=env['sha256']:raise ValueError('Environment copy failed')
    meta.update(version='online_policy_v1',frames=entries,frames_bytes=at,
                solver_sha256=digest(destination/'solver.pt'),trace_manifest=None)
    durable_json(destination/'manifest.json',meta);fsync_dir(destination)
    return dict(path=str(destination),average_bytes=at,resumable=False,requires_replay=False)


if __name__=='__main__':
    import argparse,time
    p=argparse.ArgumentParser();p.add_argument('checkpoint');p.add_argument('--summaries',action='store_true')
    a=p.parse_args();torch.set_num_threads(4);tick=time.perf_counter()
    opening=CheckpointOpening.load(a.checkpoint);loaded=time.perf_counter()-tick;queries=[]
    for ply in range(8):
        history=(1<<ply)-1
        if not opening.covers(history):continue
        start=time.perf_counter();rows=opening.rows(history)
        assert bool(torch.isfinite(rows).all()) and bool((rows>=0).all())
        torch.testing.assert_close(rows.sum(1),torch.ones(len(rows)),rtol=1e-6,atol=1e-6)
        queries.append(dict(ply=ply,seconds=time.perf_counter()-start))
    bounds=[]
    if a.summaries:
        for seat in (0,1):
            history=(1<<(5+seat))-1;start=time.perf_counter();s=opening.summary(history,seat,'cpu')
            assert bool(torch.isfinite(s.opponent_value).all())
            bounds.append(dict(seat=seat,seconds=time.perf_counter()-start))
    print(json.dumps(dict(stage='checkpoint_policy_cpu_probe',load_seconds=loaded,queries=queries,
        handoff_bounds=bounds,read_mib=opening.read_bytes/2**20,metrics=opening.metrics,
        cuda_initialized=torch.cuda.is_initialized())),flush=True)
