"""Finite recipe screen, historical-opponent evaluation only. No D1 jobs."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, copy, json, sys, time, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from scripts.run_pbs30 import atomic_json, save
from scripts.pbs30_runtime import game30, Engine
from scripts.pbs18_core import Tree
from scripts.pbs18_block_learning import row, split_mask
from scripts.pbs30_training import collect, fit
from scripts.pbs30_recipe_screen import RecipeValue, RecipeSearch, QueryReservoir, label_queries, mix_data, audit
from scripts.pbs30_range_eval import evaluate_ranges
from scripts.pbs30_evaluation import FrozenOpponent
from scripts.run_pbs30_corrected_evaluation import REFERENCE


def main(a):
    import fcntl
    out, source = Path(a.out), Path(a.source)
    out.mkdir(parents=True, exist_ok=True)
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision('high')
        torch.manual_seed(530114)
        base = torch.load(source/'checkpoint.pt', map_location='cpu', weights_only=False)
        assert base['active']['round'] == 61
        data = {k: torch.cat([r[k] for r in base['replay']]) for k in base['replay'][0]}
        manifest = dict(**vars(a), source_round=61, source_optimizer_step=max(float(s['step']) for s in base['optimizer']['state'].values()),
                        fit_only_lr=base['optimizer']['param_groups'][0]['lr'], numerical_batch=64,
                        search_updates=512, fixed_opponent=REFERENCE, confirmation_selection='top two families on combined historical wins')
        configfile = out/'config.json'
        if configfile.exists() and json.loads(configfile.read_text()) != manifest:
            raise ValueError('Recipe screen configuration changed; use a new output directory')
        atomic_json(configfile, manifest)
        summaryfile = out/'summary.json'
        summary = json.loads(summaryfile.read_text()) if summaryfile.exists() else dict(training=[], evaluations=[], candidates=[], active={})
        active = dict(round=0, training_seconds=0., targets=0.)
        active.update(summary.get('active', {}))
        d, t, c = game30('cuda')
        fixed = FrozenOpponent(REFERENCE[5:], d.device)
        started = time.perf_counter()
        def log(**kw):
            event = {**active, **kw, 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
            print(json.dumps(event), flush=True)
            with (out/'events.jsonl').open('a') as f:
                f.write(json.dumps(event)+'\n')
            atomic_json(out/'status.json', event)
        def persist():
            summary['active'] = dict(active)
            atomic_json(summaryfile, summary)
        def paused():
            if (out/'PAUSE').exists():
                log(kind='recipe_screen_paused'); persist()
                return True
            return False
        def load(state, bounded=False, epsilon=0.):
            net = RecipeValue(d, t, c, width=512, chunk=65536, bounded=bounded).to(d.device).eval()
            net.load_state_dict(state['model'])
            optimizer = torch.optim.Adam(net.parameters(), lr=.00015)
            if 'optimizer' in state:
                optimizer.load_state_dict(copy.deepcopy(state['optimizer']))
            search = RecipeSearch(d, t, net, leaf_budget=262144, canonical_batch=64, epsilon=epsilon)
            return net, optimizer, search
        def register(cid, name, family, net, bounded=False, epsilon=0., info=None):
            path = out/f'candidate_{cid:02d}.pt'
            save(path, dict(model=net.state_dict(), bounded=bounded, epsilon=epsilon, name=name, family=family))
            item = dict(id=cid, name=name, family=family, path=str(path), bounded=bounded, epsilon=epsilon,
                        audit=audit(net, data), info=info or {})
            with torch.no_grad():
                opening_search = RecipeSearch(d,t,net,canonical_batch=64,epsilon=epsilon)
                root = d.new_full((1,len(d)),1/len(d))
                trace = opening_search.solve(-1,0,root,root,512,values=False,trace=True)['trace']
                weights = torch.arange(1,513,device=d.device,dtype=torch.float64)
                opening = (trace[:,:t.shape[-1]].double()*weights[:,None,None]).sum(0)/weights.sum()
                opening = opening.T.cpu()
                save(out/f'opening_{cid:02d}.pt',opening)
                if (out/'opening_00.pt').exists():
                    initial = torch.load(out/'opening_00.pt',weights_only=True)
                    item['opening_tv'] = float(d.sum(1).cpu().double()@((opening-initial).abs().sum(1)/2))
                del opening_search, trace
            summary['candidates'] = [v for v in summary['candidates'] if v['id'] != cid]+[item]
            summary['candidates'].sort(key=lambda v: v['id'])
            summary['training'] = [v for v in summary['training'] if v['round'] != cid]+[
                dict(round=cid, training_seconds=active['training_seconds'], cumulative_targets=active['targets'],
                     fit=dict(rmse={k: item['audit']['rmse'][k] for k in ('all', 'early', 'middle', 'late')}))]
            persist(); log(kind='candidate_saved', candidate=cid, name=name, audit=item['audit'])
        def assess(cid, confirm=False):
            item = next(v for v in summary['candidates'] if v['id'] == cid)
            label = ('confirm_' if confirm else 'screen_')+item['name']
            if any(e['label'] == label for e in summary['evaluations']):
                return
            active.update(round=cid)
            state = torch.load(item['path'], map_location='cpu', weights_only=False)
            net, optimizer, search = load(state, state['bounded'], state['epsilon'])
            del optimizer
            n = a.confirm_games if confirm else a.games
            log(kind='historical_evaluation_start', label=label, games_per_seat=n)
            result = evaluate_ranges(search, 512, 1, n, 2400, log,
                                     seed=610011+1009*cid+(4000000 if confirm else 0), batch=min(2048,n),
                                     opponent=REFERENCE, fixed_opponent=fixed)
            record = {**result, 'round':cid, 'label':label, 'training_seconds':active['training_seconds'],
                      'candidate':item['name'], 'requested_games_per_seat':n,
                      'metric':'historical head-to-head; combined deficit is not exact exploitability'}
            summary['evaluations'].append(record)
            atomic_json(out/f'evaluation_{label}.json', record)
            persist(); log(kind='historical_evaluation_complete', **record)
            search.clear(); del search, net
            torch.cuda.empty_cache()
        def has(cid):
            return any(v['id'] == cid for v in summary['candidates'])

        stages = [dict(round=cid, label=name, opponent=REFERENCE, games=a.games) for cid, name in
                  [(0,'baseline'),(1,'fit_4k'),(2,'fit_8k'),(3,'fit_16k'),(4,'bounded_frozen'),
                   (5,'support_1e4_frozen'),(6,'support_1e3_frozen'),(7,'bounded_r1'),(8,'bounded_r4'),
                   (9,'support_r1'),(10,'support_r4'),(11,'query_r1'),(12,'query_r4')]]
        atomic_json(out/'precision_queue.json', dict(kind='recipe_screen_running', jobs=stages,
                    note='Historical opponent only. Separate fit/bound/support/query candidates, then fresh confirmation of finalists.'))
        log(kind='recipe_screen_start', configuration=manifest)

        # Stage A: same replay, same Adam state, constant saved LR. Save actual
        # 4k/8k/16k iterates before fit() restores its held-out-selected model.
        if not has(0):
            net, opt, search = load(base)
            register(0, 'baseline_r61', 'baseline', net)
            del net, opt, search
        if not all(has(i) for i in (1,2,3)):
            torch.manual_seed(530115)
            net, opt, search = load(base)
            active.update(round=3)
            def snapshot(step, rmse):
                if step in (4000,8000,16000):
                    cid = {4000:1,8000:2,16000:3}[step]
                    register(cid, f'fit_{step//1000}k', 'fit', net,
                             info=dict(additional_updates=step, fit_rmse=rmse,
                                       optimizer_step=max(float(s['step']) for s in opt.state.values())))
            before = time.perf_counter()
            fit(net, opt, base['replay'], 16000, 1024, manifest['fit_only_lr'], log,
                constant_lr=True, checkpoint_callback=snapshot)
            active['training_seconds'] += time.perf_counter()-before
            del net, opt, search
            torch.cuda.empty_cache()
        for cid in (0,1,2,3):
            if paused(): return
            assess(cid)

        # Stage B: frozen interventions, followed by independent refreshed
        # training branches. Each starts from the SAME round61 checkpoint.
        for cid, name, bounded, epsilon, family in (
            (4,'bounded_frozen',True,0.,'bounded'),
            (5,'support_1e4_frozen',False,.0001,'support'),
            (6,'support_1e3_frozen',False,.001,'support')):
            if paused(): return
            if not has(cid):
                net, opt, search = load(base, bounded, epsilon)
                register(cid,name,family,net,bounded,epsilon)
                del net,opt,search
                torch.cuda.empty_cache()
            assess(cid)

        for family, bounded, epsilon, ids in (
            ('bounded',True,0.,(7,8)), ('support',False,.0001,(9,10)), ('query',False,0.,(11,12))):
            checkpoint = out/f'{family}_resume.pt'
            state = torch.load(checkpoint,map_location='cpu',weights_only=False) if checkpoint.exists() else base
            done = state.get('screen_round',0)
            replay = state['replay']
            for rnd in range(done+1,5):
                if paused(): return
                active.update(round=ids[0] if rnd==1 else ids[1])
                log(kind='refresh_round_start',family=family,local_round=rnd,episodes=a.episodes)
                torch.manual_seed(771103+1009*rnd)
                net,opt,search = load(state,bounded,epsilon)
                before = time.perf_counter()
                sink = QueryReservoir(capacity=2*a.episodes,seed=77211+rnd) if family=='query' else None
                episodes = a.episodes//2 if sink is not None else a.episodes
                fresh,collection = collect(search,episodes,512,log,query_sink=sink)
                search.clear()
                if sink is not None:
                    requests = sink.take(int((fresh['last']>=0).sum()))
                    labels = label_queries(search,requests,512,log)
                    search.clear()
                    save(out/f'query_requests_r{rnd}.pt',requests)
                    save(out/f'query_targets_r{rnd}.pt',labels)
                    collection.update(query_rows=len(labels['last']),query_candidates=sink.seen,
                                      query_impossible=sink.impossible,query_holdout=audit(net,labels))
                    fresh = mix_data(fresh,labels)
                replay = (replay+[fresh])[-4:]
                fitted = fit(net,opt,replay,2000,1024,.00015,log)
                if sink is not None:
                    collection['query_holdout_after'] = audit(net,labels)
                active['training_seconds'] += time.perf_counter()-before
                active['targets'] += len(fresh['last'])
                state = dict(model={k:v.detach().cpu() for k,v in net.state_dict().items()},
                             optimizer=copy.deepcopy(opt.state_dict()),replay=replay,screen_round=rnd,
                             bounded=bounded,epsilon=epsilon)
                atomic_json(out/f'{family}_r{rnd}_training.json',dict(collection=collection,fit=fitted))
                save(out/f'{family}_r{rnd}_targets.pt',fresh)
                if rnd in (1,4):
                    cid = ids[0] if rnd==1 else ids[1]
                    register(cid,f'{family}_r{rnd}',family,net,bounded,epsilon,
                             info=dict(collection=collection,fit=fitted))
                save(checkpoint,state)
                del net,opt,search
                torch.cuda.empty_cache()
                if rnd in (1,4): assess(cid)
            # A restart may happen after checkpoint save but before evaluation.
            for cid in ids:
                if has(cid): assess(cid)

        # Confirm promising *families* with independent scoring streams. Store
        # selection before observing confirmation, never pool screening scores.
        selectionfile = out/'confirmation_selection.json'
        if selectionfile.exists():
            finalists = json.loads(selectionfile.read_text())['ids']
        else:
            winners = {}
            for e in summary['evaluations']:
                if not e['complete'] or not e['label'].startswith('screen_') or e['round']==0: continue
                item = next(v for v in summary['candidates'] if v['id']==e['round'])
                score = sum(s['win_percent'] for s in e['seats'])
                if item['family'] not in winners or score>winners[item['family']][0]:
                    winners[item['family']] = (score,item['id'])
            finalists = [0]+[v[1] for v in sorted(winners.values(),reverse=True)[:2]]
            atomic_json(selectionfile,dict(ids=finalists,metric='combined historical win rates; one candidate per family'))
        for cid in finalists:
            if paused(): return
            assess(cid,confirm=True)
        atomic_json(out/'precision_queue.json',dict(kind='recipe_screen_complete',jobs=stages,
                    note='Screen and independent historical confirmation complete. No D1 or automatic new training.'))
        log(kind='recipe_screen_complete',finalists=finalists,wall_seconds=time.perf_counter()-started)
        persist()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='artifacts/pbs30_20261104/recipe_screen')
    p.add_argument('--source',default='artifacts/pbs30_20261104/main')
    p.add_argument('--episodes',type=int,default=16384)
    p.add_argument('--games',type=int,default=2048)
    p.add_argument('--confirm-games',type=int,default=8192)
    args=p.parse_args()
    try:main(args)
    except Exception:
        Path(args.out).mkdir(parents=True,exist_ok=True)
        atomic_json(Path(args.out)/'status.json',dict(kind='recipe_screen_failed',error=traceback.format_exc(),
                    utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        raise
