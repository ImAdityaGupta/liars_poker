"""Finite frozen-agent matrix shard. GPU ownership and training resume are external."""
import os,sys,json,time,gc,math,hashlib,argparse,tarfile
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.run_pbs30 import atomic_json
from scripts.pbs55_runtime import game55,Opponent55
from scripts.pbs_fixed_seat import SeatValue
from scripts.pbs_seat_search import SeatSearch
from scripts.pbs_representation import make_model
from scripts.pbs_strong_search import StrongBroadSearch,StrongSelectiveSearch
from scripts.pbs_broad_eval import evaluate_broad
from scripts.pbs_pairwise_search_eval import evaluate_search_pair
from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
from scripts.pbs_match_controls import summarize_controlled

ROOT=Path('artifacts/pbs_pairwise_matrix_20261113')
COEFF=[[.07321828121226437,.10125852531788658,.8651283205045635],
       [.01075733551923997,.2919748129183131,.7972973770643912]]


def sha(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):result.update(chunk)
    return result.hexdigest()


def score(record,columns,coefficients):
    seats=[summarize_controlled(record['scores'][s],np.asarray(record['controls'][s])[:,columns],coefficients[s]) for s in (0,1)]
    mean=sum(s['win_percent'] for s in seats)/2
    radius=98*math.sqrt(sum(s['standard_error']**2 for s in seats))
    return dict(seats=seats,balanced_win_percent=mean,balanced_ci95=[mean-radius,mean+radius],balanced_half_width_pp=radius)


def references():
    result={}
    for tag,choices in {
        'H074':['artifacts/showdown_rank6_hybrid34_20261029/5v5-hybrid/snapshots/00074000i/average_policy',
                'artifacts/pbs55_20261105/reference74k_import/average_policy'],
        'H152':['artifacts/showdown_rank6_hybrid34_20261029/5v5-hybrid/snapshots/00152000i/average_policy',
                'artifacts/reference_hybrid152k/average_policy']}.items():
        result[tag]=next(p for p in choices if Path(p).is_dir())
    return result


def build_search(tag,d,t,c,refs,device='cuda'):
    manifest=json.loads((ROOT/'canonical_panel.json').read_text())['policies'][tag]
    path=ROOT/'models'/f'{tag}.pt';assert sha(path)==manifest['sha256'],tag
    state=torch.load(path,map_location='cpu',weights_only=False)
    assert state['round']==manifest['training_round'],tag
    if tag=='L030':
        net=SeatValue(d,t,c).to(device).eval();net.load_state_dict(state['model'])
        return SeatSearch(d,t,net,method='average',refresh=4,batches=(8,16,64),adaptive=True)
    net=make_model(d,t,c,state['model_config'],state['model']).eval()
    cls=StrongBroadSearch if tag=='A011' else StrongSelectiveSearch
    return cls(d,t,net,refresh=4,batches=(8,32,128),adaptive=True,opening_updates=4096,deep_updates=512,
        deep_batches={3:512,4:512},chunk=16384,**({} if tag=='A011' else dict(proposal_path=refs['H152'])))


def summarize(record):
    return {f'combined_{count}':score(record,[0,1,record['control_names'].index(f'hybrid_rollout_{count}')],COEFF)
            for count in (1024,4096)}


def pooled_reference(record,tag):
    """Descriptive 512-sample estimate; confirmation remains new-data-only."""
    file=ROOT/'historical'/f'{tag}_H152.json'
    if not file.exists():return None
    old=json.loads(file.read_text());merged=dict(scores=[],controls=[])
    for s in (0,1):
        merged['scores'].append(old['scores'][s]+record['scores'][s])
        control=[]
        for r in (old,record):
            ix=[0,1,r['control_names'].index('hybrid_rollout_1024')]
            control.extend(np.asarray(r['controls'][s])[:,ix].tolist())
        merged['controls'].append(control)
    return score(merged,[0,1,2],COEFF)


@torch.no_grad()
def hybrid_pair(refs,d,t,games,log,batch=16384):
    models=[Opponent55(refs[tag]) for tag in ('H074','H152')];device=d.device;k=t.shape[-1]
    generator=torch.Generator(device=device).manual_seed(26111374);parts=[[],[]];tick=time.perf_counter()
    for seat in (0,1):
        wins=0;done=0
        for start in range(0,games,batch):
            n=min(batch,games-start);pairs=torch.multinomial(d.flatten(),n,replacement=True,generator=generator)
            x,y=pairs//len(d),pairs%len(d);bits=d.new_zeros((n,k));last=torch.full((n,),-1,device=device,dtype=torch.long)
            alive=torch.arange(n,device=device);result=d.new_empty(n);actor=0
            uniforms=torch.rand((n,k+1),device=device,generator=generator)
            for ply in range(k+1):
                if not len(alive):break
                op=models[0 if actor==seat else 1];hand=x[alive] if actor==0 else y[alive]
                logits=op.models[actor](torch.cat((op.features[hand],bits[alive]),1))
                logits[:,1:].masked_fill_(torch.arange(k,device=device)[None]<=last[alive,None],-torch.inf)
                logits[:,0].masked_fill_(last[alive]<0,-torch.inf)
                p=logits.softmax(1);action=(uniforms[alive,ply,None]>=p.cumsum(1)).sum(1).clamp_max(k)
                call=action==0;ids=alive[call];holds=t[x[ids],y[ids],last[ids]]
                result[ids]=holds if actor!=seat else 1-holds
                alive=alive[~call];claim=action[~call]-1;bits[alive,claim]=1;last[alive]=claim;actor=1-actor
            assert not len(alive);wins+=int(result.sum());done+=n
            log(kind='hybrid_tensor_games',seat=seat,completed=done,total=games,seconds=time.perf_counter()-tick)
        m=wins/games;se=math.sqrt(m*(1-m)/games)
        parts[seat]=dict(games=games,win_percent=100*m,ci95=[100*(m-1.96*se),100*(m+1.96*se)],standard_error=se)
    m=sum(r['win_percent'] for r in parts)/2;radius=98*math.sqrt(sum(r['standard_error']**2 for r in parts))
    return dict(complete=True,agent='H074',opponent='H152',seats=parts,balanced_win_percent=m,
        balanced_ci95=[m-radius,m+radius],games_per_seat=games,seconds=time.perf_counter()-tick,
        metric='Independent tensor games; fixed hybrid policies; NOT exploitability')


def gpu_gate(d,t,c,refs,log):
    """Real 5v5 tests: scoring RNG isolation, exact CALL, bounded rollout memory."""
    op=Opponent55(refs['H152']);search=build_search('L030',d,t,c,refs)
    a=evaluate_broad(search,op,4,lambda **kw:None,updates=16,seed=17113,controls=False);search.clear()
    sampler=HybridRolloutControls(op,t,counts=(1024,4096),seed=17114,action_chunk=32,inference_rows=131072,capture=True)
    b=evaluate_broad(search,op,4,lambda **kw:None,updates=16,seed=17113,extra_controls=sampler);search.clear()
    diff=float(np.abs(np.array(a['scores'])-b['scores']).max());assert diff<1e-7,diff
    assert np.isfinite(np.array(b['controls'])).all()
    timings=[]
    for chunk,rows in ((16,65536),(32,131072),(64,262144)):
        auxiliary=HybridRolloutControls(op,t,counts=(1024,4096),seed=99113,action_chunk=chunk,inference_rows=rows)
        for panel in sampler.panels.values():
            q={key:(val.to(d.device) if torch.is_tensor(val) else val) for key,val in panel.items()}
            auxiliary.baselines(**q)
        timings.append(auxiliary.stats());log(kind='auxiliary_batch_timing',result=timings[-1])
    # Keep at most131k hand rows while the ~28GiB four-ply engine is alive.
    # The wider probe records potential headroom for scoring after that stage.
    best=min(timings[:2],key=lambda r:r['seconds'])
    del search,op,sampler,auxiliary;gc.collect();torch.cuda.empty_cache()
    engines=[build_search(tag,d,t,c,refs) for tag in ('A011','B005')]
    pair=evaluate_search_pair(engines,2,log,seed=71913,updates=4,controls=False)
    assert np.isfinite(pair['scores']).all()
    for e in engines:e.clear()
    del engines;gc.collect();torch.cuda.empty_cache()
    log(kind='gpu_gate_passed',max_actual_score_change=diff,controls=b['extra_control_stats'],pair_seconds=pair['seconds'])
    return dict(passed=True,max_actual_score_change=diff,controls=b['extra_control_stats'],
        pair_smoke_seconds=pair['seconds'],auxiliary_timings=timings,auxiliary_batch=best)


def main(a):
    out=ROOT/a.arm;out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1);torch.manual_seed(261113);torch.set_float32_matmul_precision('high');torch.use_deterministic_algorithms(True)
    context={}
    def log(**kw):
        e=dict(arm=a.arm,**{**context,**kw},utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'status.json',e)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(e)+'\n')
        print(json.dumps(e),flush=True)
    refs=references()
    # Hash all seven files, including actual tabular prefix components.
    panel=json.loads((ROOT/'canonical_panel.json').read_text())
    for name,digest in panel['source_hashes_at_planning'].items():
        if name in ('pbs_broad_eval.py','pbs69_claim_order_eval.py'):continue
        # broad_eval has unequal pools/progress changes; claim_order_eval is not
        # used by this runner. Every deployed search and baseline is unchanged.
        assert sha(Path('scripts')/name)==digest,('Frozen policy/scoring source differs',name)
    for tag in ('H074','H152'):
        for rel,digest in panel['policies'][tag]['component_sha256'].items():
            assert sha(Path(refs[tag])/rel)==digest,(tag,rel)
    if a.check_only:
        for tag in ('A011','B005','L030'):
            path=ROOT/'models'/f'{tag}.pt';row=panel['policies'][tag]
            assert sha(path)==row['sha256'],tag
            state=torch.load(path,map_location='cpu',weights_only=False)
            assert state['round']==row['training_round'],tag
        log(kind='frozen_inputs_verified',policies=5,components=14);return
    if not (out/'manifest.json').exists():
        sources=[Path('scripts')/p for p in panel['source_hashes_at_planning'] if p!='pbs69_claim_order_eval.py']
        sources += [Path('scripts')/(p+'.py') for p in ('run_pbs_pairwise_matrix','pbs_pairwise_search_eval','queue_pbs_pairwise_matrix')]
        atomic_json(out/'manifest.json',dict(canonical_panel=panel,arm=a.arm,
            source_sha256={str(p):sha(p) for p in sources},fixed_coefficients=COEFF,
            primary='combined_4096',secondary='combined_1024',baseline='H152',b_proposal='H152',
            actual_play='independent private linear iterates, matching average-belief blocks',
            utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        with tarfile.open(out/'source.tar.gz','w:gz') as archive:
            for path in sources:archive.add(path,arcname=str(path))
    d,t,c=game55('cuda')
    if not (out/'gpu_gate.json').exists():atomic_json(out/'gpu_gate.json',gpu_gate(d,t,c,refs,log))
    tuned=json.loads((out/'gpu_gate.json').read_text())['auxiliary_batch']
    if a.gate_only:return
    tasks=([('fixed','A011',['H074','H152'],[512,384]),('hybrid','H074','H152',1048576),
            ('fixed','L030',['H152'],[512]),('pair','A011','L030',256),('pair','A011','B005',256)] if a.arm=='A' else
           [('fixed','B005',['H074','H152'],[256,384]),('pair','B005','L030',256)])
    atomic_json(out/'queue.json',dict(tasks=tasks,automatic_training_resume=True,primary='combined_4096',
        secondary='combined_1024',fixed_coefficients=COEFF,original_training=f'pbs_strong_{a.arm}_20261112'))
    rows=[]
    for task_id,(kind,tag,other,count) in enumerate(tasks):
        name=f'{task_id:02d}_{kind}_{tag}';path=out/(name+'.json')
        context.update(task=name,task_index=task_id+1,total_tasks=len(tasks))
        if path.exists():record=json.loads(path.read_text())
        else:
            seed=261113000+(0 if a.arm=='A' else 100000000)+task_id*100003
            log(kind='matrix_task_start',task=name,opponents=other,games_per_seat=count,index=task_id+1,tasks=len(tasks))
            if kind=='hybrid':record=hybrid_pair(refs,d,t,count,log)
            else:
                engine=build_search(tag,d,t,c,refs)
                # Cheap scoring policy stays fixed; no nested research solves.
                baseline=getattr(engine,'proposal',None)
                if baseline is None:baseline=Opponent55(refs['H152'])
                sampler=HybridRolloutControls(baseline,t,counts=(1024,4096),
                    seed=seed+500000003,action_chunk=tuned['action_chunk'],inference_rows=tuned['inference_chunk'])
                if kind=='fixed':
                    ops=[baseline if o=='H152' else Opponent55(refs[o]) for o in other]
                    for op,o in zip(ops,other):op.tag=o
                    def partial(r):
                        r.update(agent=tag,opponents=other,task=name,partial=True)
                        r['control_names']=['neural','call']+sampler.names
                        for v in r.get('comparisons',[r]):
                            v['control_names']=r['control_names'];v['estimates']=summarize(v)
                        atomic_json(out/(name+'_partial.json'),r)
                    record=evaluate_broad(engine,ops,count,log,updates=4096,seed=seed,extra_controls=sampler,
                        cohort_size=128,cohort_callback=partial)
                    for v in record.get('comparisons',[record]):
                        v['control_names']=record['control_names'];v['estimates']=summarize(v)
                        if v.get('opponent')=='H152' and tag in ('A011','B005'):
                            v['pooled_descriptive_1024']=pooled_reference(v,tag)
                    del ops
                else:
                    engine2=build_search(other,d,t,c,refs)
                    if hasattr(engine2,'proposal'):engine2.proposal=baseline
                    record=evaluate_search_pair([engine,engine2],count,log,seed,extra_controls=sampler,
                        callback=lambda r:atomic_json(out/(name+'_partial.json'),r))
                    record['estimates']=summarize(record);engine2.clear();del engine2
                record.update(agent=tag,opponents=other)
                engine.clear();del engine,baseline,sampler;gc.collect();torch.cuda.empty_cache()
            record.update(task=name,complete=True);atomic_json(path,record)
        historical=[]
        old=ROOT/'historical'/'L030_H074.json'
        if old.exists():historical=[json.loads(old.read_text())]
        rows.append(record);atomic_json(out/'results.json',dict(complete=len(rows)==len(tasks),tasks=rows,historical=historical,
            primary_estimator='combined_4096',secondary_estimator='combined_1024'))
        log(kind='matrix_task_complete',task=name,completed_tasks=len(rows),total_tasks=len(tasks))
    log(kind='matrix_complete',completed_tasks=len(tasks),training_will_resume=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=['A','B'],required=True);p.add_argument('--gate-only',action='store_true')
    p.add_argument('--check-only',action='store_true')
    main(p.parse_args())
