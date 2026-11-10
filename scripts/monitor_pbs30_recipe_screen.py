"""Recipe-screen view of the shared read-only PBS monitor."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import monitor_pbs30 as monitor

monitor.HTML = monitor.HTML.replace('PBS30 learning','PBS30 recipe screen').replace(
    '30-claim PBS learning','30-claim value recipe screen').replace(
    '<option value="round">Learning round</option>','<option value="round" selected>Candidate ID</option>').replace(
    'Measured attack gap','Deficit against historical policy').replace(
    'D1 is approximate; intervals cover game sampling only.',
    'This is head-to-head performance, NOT exploitability. Intervals cover public-trajectory sampling.').replace(
    'Measured gap (%)','Historical deficit (%)').replace(
    'Corrected protocol shown once available; earlier numerical protocols remain in the records below.',
    'Screening and independent confirmation shown separately. Hover for candidate names.').replace(
    "name:'P'+(s+1)+' vs '+(op==='d1'?'D1':'historical policy')",
    "name:'P'+(s+1)+' '+op").replace(
    "e.opponent||'d1'", "e.label.startsWith('confirm_')?'confirmation':'screening'").replace(
    'Held-out target RMSE','Held-out bootstrap target RMSE').replace(
    'Gap [95% CI]','Historical deficit [95% CI]').replace(
    '</b>round</div>','</b>candidate</div>').replace(
    "+'Round '+j.round", "+'Candidate '+j.round+' '+j.label").replace(
    "mode:'lines+markers'", "mode:'markers'")

if __name__=='__main__':monitor.main()
