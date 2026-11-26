"""Preserve a promising finite candidate's weights and exact source receipt."""
import argparse,hashlib,json,shutil,time,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT/'artifacts/pbs_sog_learning_lab_20261121'
FILES=['pbs_sog.py','pbs_repair_search.py','pbs_gsg_search.py','pbs_rectangular_search.py',
       'pbs_sog_matrix_value.py','pbs_sog_explicit_choice.py','pbs_sog_evaluation.py',
       'pbs_block_response_service.py','pbs_sog_learning_lab.py','pbs_representation.py',
       'pbs_fixed_seat.py','pbs55_bounded_value.py','run_pbs_sog.py','evaluate_pbs_sog_learning_lab.py']

def main(a):
    out=LAB/'frozen'/a.tag;out.mkdir(parents=True,exist_ok=True)
    source=LAB/(a.model+'.pt');destination=out/'model.pt'
    if not destination.exists():shutil.copyfile(source,destination)
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest(source)==digest(destination)
    files={name:digest(ROOT/'scripts'/name) for name in FILES}
    receipt=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),model=a.model,
                 model_sha256=digest(source),source_sha256=files)
    path=out/'receipt.json'
    if path.exists():
        previous=json.loads(path.read_text())
        assert previous['model_sha256']==receipt['model_sha256'] and previous['source_sha256']==files
    else:
        path.write_text(json.dumps(receipt,indent=2))
        with zipfile.ZipFile(out/'source.zip','w',zipfile.ZIP_DEFLATED) as z:
            for name in FILES:z.write(ROOT/'scripts'/name,'scripts/'+name)
    print(json.dumps(dict(path=str(out),model_bytes=destination.stat().st_size,sha256=receipt['model_sha256'])))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--model',required=True);main(p.parse_args())
