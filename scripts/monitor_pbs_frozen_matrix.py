"""Live fixed-policy matrices, preserving all previous dashboard routes."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import shutil
from http.server import ThreadingHTTPServer
from scripts.monitor_pbs_gadget import Handler as PreviousHandler
from scripts.control_pbs_frozen_matrix import ROOT,OUT
from scripts.control_pbs_leaf_study import utc
from scripts.pbs_frozen_matrix_report import matrices,ORDER,with_final_matches
from scripts.pbs_frozen_checkpoint_stats import with_192_checkpoint
from scripts.pbs_continuation_process import running


def read(p):
    try:return json.loads(p.read_text())
    except FileNotFoundError:return {}


def payload():
    data=read(OUT/'result.json');status=read(OUT/'status.json') or read(OUT/'validation_status.json')
    state='not started'
    worker=read(OUT/'worker.json') or read(OUT/'validation_worker.json')
    try:
        path=Path(f'/proc/{worker["pid"]}');command=(path/'cmdline').read_bytes()
        if b'pbs_frozen_matrix' in command or b'finish_pbs_g0_n2' in command:
            st=(path/'stat').read_text().rsplit(')',1)[1].split()[0]
            state='paused' if st in ('T','t') else 'exited' if st=='Z' else 'running'
    except (OSError,KeyError):pass
    if status.get('stage') in ('complete','failed','validation_failed'):state=status['stage']
    extension=read(OUT/'topup_supervisor.json')
    if extension:
        data['schedule']=extension['schedule']
        data['supervisor']=extension
        if state in ('complete','failed','not started','exited') and extension.get('state') in ('queued','watching','recovering'):
            state='handoff / recovery pending'
        if extension.get('state') in ('blocked','failed'):
            state='supervisor '+extension['state']
    data['pairs']=[with_192_checkpoint(p,OUT) for p in data.get('pairs',[])]
    final=OUT.parent/'continuation_games_20261126/final'
    data=with_final_matches(data,[read(final/f'matches/{name}/result.json') for name in ('G50','H152','G100','G0','A011')])
    queue=read(final.parent/'queue.json')
    if queue:
        state=queue.get('stage','not started')
        if state=='running' and not running(read(final.parent/'launch.json'),'scripts.queue_pbs_continuation_games'):
            state='owner exited'
        status=read(final.parent/'status.json')
        data['schedule']=dict(note=('2x2_50: indefinite head-to-head top-ups against G50/H152/G100/G0/A011. Eight-game cohorts across opponents; cumulative targets increase by64 per seat with no final cap. Own-D1/minraise work is paused with scores retained. A011 uses cached private opening blocks.' if queue.get('indefinite') else '2x2_50: own-D1/minraise panels and matches against H152/G50/G100/G0/A011, through256 trajectories per seat. The next matchup stage interleaves eight-game cohorts. A011 uses cached private opening blocks; earlier scores are retained.'))
    if queue.get('indefinite'):
        active=queue.get('opponents') or ['H152','G50','G100','G0','A011']
        data['schedule']=dict(note='2x2_50: indefinite head-to-head top-ups against '+', '.join(active)+'. Eight-game cohorts in both seats; cumulative targets increase by64 with no final cap. Other matchups and attackers are paused; their saved results remain visible.')
    balanced,seats=matrices(data.get('pairs',[]))
    return dict(**{k:v for k,v in data.items() if k not in ('utc','status')},utc=utc(),status=status,
        state=state,order=ORDER,balanced=[dict(row=a,column=b,**v) for (a,b),v in balanced.items()],
        seats=[dict(row=a,column=b,**v) for (a,b),v in seats.items()],
        disk_free_gib=shutil.disk_usage(OUT).free/2**30,validation=read(OUT/'smoke.json'))


class Handler(PreviousHandler):
    def do_GET(self):
        route=self.path.split('?')[0]
        if route=='/api/context':
            study=OUT.parent/'context_research_20261126'
            fits={p.parent.name:{name:{k:v.get(k) for k in ('best','seconds','steps')} for name,v in read(p).items()}
                  for p in sorted(study.glob('*/summary.json'))}
            result=dict(status=read(study/'status.json'),queue=read(study/'queue.json'),
                collection=read(study/'collection.json'),fit=fits,broader=read(study/'broader_data/progress.json'),
                capacity=read(study/'capacity_oracle.json'),dense_capacity=read(study/'dense_capacity.json'),
                bayesian_checks=read(study/'bayesian_checks.json'),bayesian_fit=read(study/'bayesian_fit.json'),
                matched_bayesian=read(study/'matched_bayesian.json'),
                bayesian_engine=read(study/'bayesian_engine_checks.json'),
                bayesian_decisions=read(study/'bayesian_decisions.json'),
                bayesian_holdout={k:v for k,v in read(study/'bayesian_holdout.json').items() if k!='rows'},
                bayesian_fresh_decisions=read(study/'bayesian_fresh_decisions.json'),
                bayesian_speed=read(study/'bayesian_engine_speed.json'),
                dense_teacher=read(study/'dense_teacher_probe.json'),strategy_bank=read(study/'strategy_bank_probe.json'),
                strategy_bank_attack=read(study/'strategy_bank_attack.json'),
                dense_supervision=read(study/'dense_supervision/manifest.json'),dense_supervision_fit=read(study/'dense_supervision_fit.json'),
                dense_supervision_decisions=read(study/'dense_supervision_decisions.json'),
                grafted_gap=read(study/'context_grafted_gap.json'),
                supervision_audit=read(study/'dense_supervision_audit.json'),
                call_ties=read(study/'call_tie_audit.json'),
                density_collection=read(study/'density_collection.json'),density_fit=read(study/'density_fit.json'),
                density_inspection=read(study/'density_model_inspection.json'),
                multiaction_fit=read(study/'multiaction_fit.json'),routing_fit=read(study/'routing_fit.json'),
                density_transfer=read(study/'density_transfer.json'),
                small_game_extended=read(study/'small_game_extended.json'),
                small_game_actor_only=read(study/'small_game_actor_only.json'),
                small_game_final=read(study/'small_game_final_check.json'),
                feasibility=read(study/'data_feasibility.json').get('data',{}),
                local=read(study/'local_comparison.json'),
                policies=[read(p) for p in sorted((study/'policy2').glob('*/n*/result.json'))],
                disk_free_gib=shutil.disk_usage(OUT).free/2**30,utc=utc())
            body=json.dumps(result,allow_nan=False).encode();kind='application/json'
        elif route=='/context':body=(ROOT/'scripts/pbs_context_dashboard.html').read_bytes();kind='text/html; charset=utf-8'
        elif route=='/api/mstudy':
            study=OUT.parent/'m_structure_20261126'
            result=dict(status=read(study/'status.json'),queue=read(study/'queue.json'),
                baseline=read(study/'baseline_fit.json'),fit=read(study/'fit_summary.json'),
                smoke=read(study/'smoke.json'),disk_free_gib=shutil.disk_usage(OUT).free/2**30,
                scores=[read(p) for p in sorted(study.glob('*/n*/result.json'))],utc=utc())
            body=json.dumps(result,allow_nan=False).encode();kind='application/json'
        elif route=='/mstudy':body=(ROOT/'scripts/pbs_m_structure_dashboard.html').read_bytes();kind='text/html; charset=utf-8'
        elif route=='/api/matrix':body=json.dumps(payload(),allow_nan=False).encode();kind='application/json'
        elif route in ('/','/matrix'):
            body=(ROOT/'scripts/pbs_frozen_matrix_dashboard.html').read_bytes();kind='text/html; charset=utf-8'
        else:return super().do_GET()
        try:
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Cache-Control','no-store')
            self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        except (BrokenPipeError,ConnectionResetError):pass


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--replace-pid',type=int)
    p.add_argument('--port',type=int,default=18813);a=p.parse_args()
    if a.launch:
        if a.replace_pid:
            cmd=Path(f'/proc/{a.replace_pid}/cmdline').read_bytes()
            assert b'scripts.monitor_pbs_gadget' in cmd or b'scripts.monitor_pbs_frozen_matrix' in cmd
            os.kill(a.replace_pid,signal.SIGTERM)
        with (OUT/'dashboard.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u','-m','scripts.monitor_pbs_frozen_matrix','--port',str(a.port)],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
        print(child.pid)
    else:ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()
