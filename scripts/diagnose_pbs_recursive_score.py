"""Replay the failed compact comparison trajectory without changing its records."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import run_pbs_recursive_matches as run


@run.torch.no_grad()
def main():
    run.verify_pause()
    d, t, c = run.setup()
    identity = run.read(run.BASE/'manifest.json')['identity']
    bank = run.load_bank(run.BASE/'opening', identity)
    model = run.make_agent('N006', d, t, c, {}).search
    suffix = run.CompactBlockSearch(model, base_depth=2, **run.RECIPE)
    store = run.ReadThroughStore(run.OLD/'queries_p1.sqlite',
        run.OUT/'diagnostic_queries_p1.sqlite', dict(**identity, seat=0))
    try:
        pop = run.BlockPopulation(model, 0, 512, 8, seed=identity['seed'],
            batch=4, store=store, opening_bank=bank)
        prefix = run.torch.load(run.BASE/'prefixes/confirmation_p1_00025.pt',
            map_location='cpu', weights_only=False)
        proxy = run.ReportingHandoff(model, suffix)
        proxy.history = prefix.get('history', 0)
        def log(**kw):
            proxy.action(kw)
            print(run.json.dumps(kw), flush=True)
        proxy.progress = log
        score = run.walk(proxy, run.BlockD1(pop), 0, prefix['job']['seed'],
            state=prefix, log=log)
        run.atomic_json(run.OUT/'failed_score_diagnostic.json', score)
        print(run.json.dumps(score), flush=True)
    finally:
        store.close()


if __name__ == '__main__':
    main()
