"""CPU-only audit of exact input duplication and history-based holdout."""
import collections,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from scripts.pbs_sog_data import input_key
from scripts.pbs_sog_learning_lab import split
torch.set_num_threads(1)
OUT=ROOT/'artifacts/pbs_sog_learning_lab_20261121'
rows=[]
for name in ('labels.pt','expanded_labels.pt','query_coverage_labels.pt'):
    rows.extend(torch.load(OUT/name,map_location='cpu',weights_only=False))
groups=collections.defaultdict(list)
for r in rows:groups[r.get('key') or input_key(r)].append(r)
leaks=[group for group in groups.values() if len({split(r)==0 for r in group})>1]
differences=[]
for group in groups.values():
    if len(group)<2:continue
    first=torch.cat((group[0]['v0'],group[0]['v1']))
    differences.extend(float((torch.cat((r['v0'],r['v1']))-first).abs().max()) for r in group[1:])
report=dict(rows=len(rows),unique_inputs=len(groups),duplicated_rows=len(rows)-len(groups),
    exact_inputs_crossing_train_holdout=len(leaks),rows_in_crossing_groups=sum(map(len,leaks)),
    maximum_duplicate_target_difference=max(differences,default=0),
    histories=len({r['history'] for r in rows}),plies=dict(collections.Counter(r['ply'] for r in rows)),
    actor_counts=dict(collections.Counter(r['actor'] for r in rows)),
    claim_bands=dict(collections.Counter(r['last']//12 for r in rows)))
(OUT/'data_split_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
