"""Build an explicit proposed copy list; no remote changes or payload transfers."""
import collections
import hashlib
import json
from pathlib import Path
import shutil
from scripts.prepare_old_research_selection import ROOT, OUT, LAB


def main():
    remote=json.loads((OUT/'61054688/current_selected_inventory.json').read_text())
    local=json.loads((OUT/'local_catalog_index.json').read_text())
    migration=json.loads((ROOT/'artifacts/pbs_migration_20261117/manifest.json').read_text())['files']
    hashes=collections.defaultdict(list)
    for entries in local.values():
        for row in entries:
            if row.get('sha256'): hashes[row['sha256']].append(row)
    wanted={}
    def add(name,group,reason):
        if name in remote:
            wanted[name]=dict(group=group,reason=reason,**remote[name])
    opening_prefix=LAB+'five_search_20261124/openings/'
    openings=('opening256k','opening256k_grow16','opening4ply','opening4ply_plus1m')
    for op in openings:
        paths=[n for n in remote if n.startswith(opening_prefix+op+'/')]
        assert len(paths)==8,(op,len(paths))
        for n in paths: add(n,'C1–C5 playable openings','Four unique frozen openings; C1/C3 share one')
    for name, row in remote.items():
        p=Path(name); size=row['bytes']
        if name.startswith(LAB+'continuation_games_20261126/data/'):
            add(name,'Original 2x2 labels','Preserve complete original training/validation inputs and teacher labels')
        if name.startswith(LAB+'continuation_games_20261126/fit512/') and (p.name=='model.pt' or p.suffix in ('.json','.jsonl','.log')):
            add(name,'2x2 fitting and provenance','Dense comparator, game model and fitting diagnostics; omit duplicate per-claim tensors')
        if name.startswith('artifacts/pbs55_20261105/reference74k_import/'):
            add(name,'H074 playable reference','Historical matrix reference not found in the checked laptop policy archives')
        if name.startswith('artifacts/pbs18_20261103/') and (p.name in ('model.pt','dataset.pt') or '/bootstrap_depth4/selected_deployment/' in name):
            add(name,'18-claim testbed','Small learned models, representative saved roots and selected deployment')
        if name.startswith('artifacts/pbs18_20261104/') and (
            '/block_learning/final/' in name or '/block_learning/final_round16/' in name or
            name.endswith('/block_learning/round16/targets.pt') or name.endswith('/network_opening_oracle_tail/queried_labels.pt')):
            add(name,'18-claim testbed','Final block models/policies plus compact target sets')
        if name.startswith('artifacts/pbs30_20261104/') and (
            p.name in ('round0000.pt','round0061.pt','targets0001.pt','targets0061.pt','query_targets_r4.pt') or
            '/recipe_screen/candidate_' in name or '/recipe_screen/opening_' in name):
            if '/smoke/' not in name:
                add(name,'30-claim testbed','Initial/final baseline, fitting comparison models and three representative target batches')
        if name.startswith('artifacts/pbs_matrix_extension_20261116/') and (p.name=='model_f0006.pt' or p.suffix=='.py'):
            add(name,'N006 and legacy deployment','Frozen N006 and isolated historical source used in the matrix')
        if name.startswith('artifacts/pbs_pairwise_matrix_20261113/') and (p.name=='source.tar.gz' or p.suffix=='.pt'):
            add(name,'N006 and legacy deployment','Canonical model dependencies; subtract verified local model copies')
        record_roots=('artifacts/pbs18_20261103/','artifacts/pbs18_20261104/','artifacts/pbs30_20261104/',
                      'artifacts/pbs_matrix_extension_20261116/','artifacts/pbs_pairwise_matrix_20261113/',LAB)
        if name.startswith(record_roots) and p.suffix in ('.json','.jsonl','.log','.md','.npz') and size < 10*2**20:
            if not any(s in name.lower() for s in ('/cache','/plans/','/__pycache__/')) and '/data/' not in name and '/openings/' not in name:
                if name not in wanted: add(name,'Research records','Scores, settings, diagnostics and logs from selected studies')
    # Required common dependencies already in the verified 22-file reference bundle.
    refs=json.loads((ROOT/'artifacts/showdown55_references_20261129/manifest.json').read_text())['files']
    common=[r for r in refs if r['path'].endswith(('projected_payoff.pt','source.tar.gz','scores_and_provenance.tar.gz'))]
    copy=[]; covered=[]
    for name,row in sorted(wanted.items()):
        row=dict(path=name,**row)
        prior=migration.get(name,{})
        if prior.get('bytes')==row['bytes'] and prior.get('sha256'):
            row['historical_source_sha256']=prior['sha256']
        evidence=[r for r in local.get(name,[]) if r['bytes']==row['bytes']]
        if row.get('historical_source_sha256'):
            evidence+=hashes.get(row['historical_source_sha256'],[])
        # Only a historical source hash match or a verified frozen-reference
        # manifest can justify deduplicating payloads here; size alone cannot.
        confirmed=[e for e in evidence if e.get('sha256') and (
            e['sha256']==row.get('historical_source_sha256') or 'showdown55_references_20261129/manifest' in e['catalog'].replace('\\','/'))]
        loose=ROOT/name
        if not confirmed and row.get('historical_source_sha256') and loose.is_file() and loose.stat().st_size==row['bytes']:
            with loose.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
            if digest==row['historical_source_sha256']:
                confirmed=[dict(path=name,sha256=digest,bytes=row['bytes'],catalog='Fresh local loose-file hash')]
        if confirmed:
            row['local_evidence']=confirmed[:2];covered.append(row)
        else: copy.append(row)
    stats={}
    for row in copy:
        bucket=stats.setdefault(row['group'],dict(files=0,bytes=0))
        bucket['files']+=1;bucket['bytes']+=row['bytes']
    result=dict(status='Selection ready; source hashing and transfer verification remain',instance=61054688,
                no_deletion_authorized=True,stored_payload_bytes=sum(r['bytes'] for r in copy),
                note='Exact listed file lengths, not a measured compressed-archive length. Source hashes from November17 are historical, not freshly rehashed remotely.',
                groups=stats,copy=copy,covered=covered,common_dependencies_already_local=common,
                laptop_free_bytes=shutil.disk_usage(ROOT).free,
                exclusions=['Unselected resumable checkpoints, optimizer/replay states and repetitive model/policy intermediates',
                            'Opening reconstruction, attacker, per-match and later-plan caches',
                            'Duplicate H152/G/2x2 reference uploads and existing archive payloads',
                            'Unequal-hand policy copies already covered by parked/meta/forks/GPU-A archives and hash-matched web source files'],
                restore_gates=['Hash every selected remote file while packing; compare historical hashes where available',
                               'Stream archive to laptop; verify archive hash and each decompressed member without extracting giant arrays',
                               'Load H074/N006 and query all four C openings in an isolated runtime before retiring source',
                               'Complete and verify the separate S6 archive/storage plan; do not treat this manifest as permission to delete'])
    path=OUT/'61054688/copy_manifest_20261202.json'
    path.write_text(json.dumps(result,indent=2))
    (OUT/'61054688/copy_files_20261202.txt').write_text(''.join(r['path']+'\n' for r in copy))
    (OUT/'selection_summary_20261202.json').write_text(json.dumps({k:v for k,v in result.items() if k not in ('copy','covered')},indent=2))
    print(json.dumps(dict(groups=stats,total_bytes=result['stored_payload_bytes'],files=len(copy),already_local_files=len(covered),
                          already_local_bytes=sum(r['bytes'] for r in covered),free_bytes=result['laptop_free_bytes']),indent=2))


if __name__=='__main__':main()
