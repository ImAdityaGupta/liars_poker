"""Gate the long extension on the resumed smoke's evaluation selection."""
import json
from pathlib import Path

out=Path('artifacts/pbs18_20261104/block_learning_smoke')
rows=json.loads((out/'summary.json').read_text())
assert [r['round'] for r in rows]==[0,1,2]
assert 'evaluation' in rows[0] and 'evaluation' in rows[1]
assert 'evaluation' not in rows[2]
final=json.loads((out/'final_round02/summary.json').read_text())
assert Path(final['source']).name=='round02'
assert (out/'final/independent.json').exists(), 'Original final result must be retained'
assert (out/'final_round02/independent.json').exists()
print('Extension smoke passed: resumed history, skipped intermediate evaluation, evaluated last model, retained previous results.',flush=True)
