"""PBS69 fixed-opponent learning curves, actual sample counts and live progress."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import monitor_pbs30 as monitor

def add_confirmation(result,folder):
    source=folder.parent/'eval_optimization'
    try:
        row=json.loads((source/'pool_confirmation.json').read_text())
        r=row['result']
        record={k:r[k] for k in ('seats','opponent','gap_percent','gap_ci95','updates','particles','seconds')}
        record.update(round=3,training_seconds=1584.836775,label='B_precision_confirmation')
        result.setdefault('evaluations',[]).append(record)
    except (OSError,ValueError,KeyError):
        try:
            status=json.loads((source/'pool_status.json').read_text())
            if status.get('kind') in ('pool_start','claim_order_search','claim_order_search_start') and result.get('status',{}).get('kind')=='paused':
                result['status']={**status,'kind':'independent precision confirmation (training paused)'}
        except (OSError,ValueError):pass
    return result

monitor.transform_result=add_confirmation
monitor.HTML=monitor.HTML.replace('PBS30 learning','PBS69 learning').replace('30-claim PBS learning','69-claim PBS learning').replace(
 'Measured attack gap','Combined deficit against fixed opponents').replace(
 'D1 is approximate; intervals cover game sampling only.','Head-to-head scores, not exploitability. Best opponent uses mu11+S1 and rho07 extended5k+S2.').replace(
 'Measured gap (%)','Fixed-opponent deficit (%)').replace(
 "(op==='d1'?'D1':'historical policy')","op").replace(
 'Corrected protocol shown once available; earlier numerical protocols remain in the records below.',
 'B, J, and mu11/rho07. Independent public trajectories with private hands integrated.').replace(
 'Held-out target RMSE','Held-out bootstrap target RMSE').replace('Evaluation queue','Run configuration').replace(
 'a=data.active||s','a={...(data.active||{}),...s}')
if __name__=='__main__':monitor.main()
