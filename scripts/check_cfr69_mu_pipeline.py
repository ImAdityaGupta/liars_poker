"""Bounded VM checks for mu's new storage/solver/diagnostic/evaluation wiring."""
import argparse,json,os,shutil,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.run_cfr69_nested_table_first import NestedTableCFR,write_json
from scripts.optimize_cfr69_mu_early import optimize
from scripts.evaluate_cfr69_mu import evaluate

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);a=ap.parse_args()
    root=a.root;frozen=json.loads((root/'frozen_s.json').read_text());suffix=frozen['suffix'];seed=root/'seed_s'
    work=root/'smoke';work.mkdir(exist_ok=True);start=time.time();torch.set_num_threads(1)
    def run(script,args):
        subprocess.run([sys.executable,'-u','scripts/'+script,*map(str,args)],check=True)
    # Actual rollout blocks and an interrupted-build simulation. Copy only the
    # first completion marker, so the second block must be recomputed on resume.
    first=work/'column';second=work/'resumed'
    common=['--blueprint',suffix,'--snapshot',seed,'--defender-seat',0,'--base-table',root/'table_metadata',
            '--count',8,'--workers',2,'--root-batch',4,'--fetch-batch',512,'--reps',2,'--mode','cached',
            '--draw','gpu','--resume-dense','--seed',20268200,'--opponent','d1']
    if not (first/'metrics.json').exists():run('benchmark_cfr69_p2_four_claim.py',['--output',first,*common])
    if not (second/'metrics.json').exists():
        second.mkdir(exist_ok=True)
        for name in ('dense_identity.json','values.npy','first_actions.npy'):shutil.copy2(first/name,second/name)
        (second/'done').mkdir(exist_ok=True);shutil.copy2(first/'done/b_0.json',second/'done/b_0.json')
        run('benchmark_cfr69_p2_four_claim.py',['--output',second,*common])
    np.testing.assert_array_equal(np.load(first/'values.npy'),np.load(second/'values.npy'))
    assert json.loads((second/'metrics.json').read_text())['reused_roots']==4
    # Sparse synthetic full-shape files exercise indexing and real CFR kernels
    # without paying for another production column. They are never a run input.
    synthetic=work/'synthetic';synthetic.mkdir(exist_ok=True)
    leaf=synthetic/'values.npy'
    if not leaf.exists():
        mm=np.lib.format.open_memmap(leaf,mode='w+',dtype=np.float16,shape=(52394,14160))
        mm[:8]=np.load(first/'values.npy');mm.flush();del mm
    np.save(synthetic/'indices.npy',np.arange(52394));np.save(synthetic/'public_indices.npy',np.arange(52394))
    solver=NestedTableCFR(Path(suffix),root/'table_metadata',778,leaf_columns=[leaf],seed_prefix=seed)
    od=torch.zeros_like(solver.open_regret);rd=torch.zeros_like(solver.response_regret)
    fd=torch.zeros_like(solver.p2_first_regret);md=torch.zeros_like(solver.menu_regret)
    for i in range(2):
        solver.iteration=i+1;od.zero_();rd.zero_();fd.zero_();md.zero_()
        for _ in range(2):solver.p1_batch(32,response_delta=rd,open_delta=od)
        solver.open_regret.add_(od).clamp_min_(0);solver.response_regret.add_(rd).clamp_min_(0)
        for _ in range(2):solver.p2_batch(32,first_delta=fd,menu_delta=md)
        solver.p2_first_regret.add_(fd).clamp_min_(0);solver.menu_regret.add_(md).clamp_min_(0)
    solver.export_p1(work/'snapshot');solver.checkpoint(work)
    expected=solver.open_regret.clone();solver.open_regret.zero_();solver.resume(work)
    torch.testing.assert_close(solver.open_regret,expected,atol=0,rtol=0)
    for name in ('opening','response'):
        x=np.load(work/'snapshot'/f'{name}.npy');assert np.isfinite(x).all() and x.min()>=0
        np.testing.assert_allclose(x.sum(-1),1,atol=2e-6)
    del solver,od,rd,fd,md;torch.cuda.empty_cache()
    result=optimize(root,seed,leaf,work/'optimized')
    # Independent older M09 audit: opposite payoff sign and a separate loop.
    from scripts.audit_cfr69_m09_early_p2_r9 import optimize_first_reply
    ref=optimize_first_reply(Path(suffix),seed,root/'table_metadata',leaf,work/'reference')
    # Equivalent tied actions can differ because the two implementations sum
    # in a different order. Compare their objective, not the argmin's identity.
    scores=np.load(work/'optimized/p1_first_reply_values.npy')
    ref_value=scores[np.arange(69)[:,None],np.arange(126)[None,:],ref[6]+1]
    np.testing.assert_allclose(ref_value,scores.min(2),atol=1e-12,rtol=0)
    assert abs(result['p1_win_saved_leaf_prediction']-(1-ref[7]['optimized_p2_win_saved_leaf_prediction']))<1e-9
    del ref;torch.cuda.empty_cache()
    evaluate(root,seed,work/'evaluation',games=256,batch=256)
    evaluate(root,seed,work/'optimized',games=256,batch=256,early=work/'optimized/p2_first_optimized.npy')
    evaluate(root,work/'snapshot',work/'evaluation_new',games=256,batch=256,only='D1')
    write_json(root/'smoke_passed.json',dict(seconds=time.time()-start,dense_resume_rows_reused=4,
        resumed_values_identical=True,cfr_updates=2,cfr_checkpoint_roundtrip=True,
        optimized_first_reply_matches_independent_M_audit=True,evaluations=['B','J','full S','own D1','optimized first + D1','new prefix own D1'],
        note='Synthetic leaves are confined to smoke/synthetic; production uses freshly built columns.'))

if __name__=='__main__':main()
