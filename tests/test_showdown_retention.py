import json
from scripts.showdown_retention import retain_neural,retain_meta


def put(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data))


def test_neural_keeps_scores_unscored_and_pinned(tmp_path):
    for i in range(1,21):
        name=f'{i:08d}i';put(tmp_path/'snapshots'/name/'READY.json',dict(iteration=i))
        if i<20:put(tmp_path/'sampled_evaluation'/name/'summary.json',dict(snapshot=name,p_first=i,p_second=20-i,exploitability_estimate=abs(i-10)))
    put(tmp_path/'storage_pins.json',dict(snapshots=['00000005i']))
    keep=retain_neural(tmp_path,compress=False)
    assert {'00000001i','00000005i','00000010i','00000019i','00000020i'}<=set(keep)
    assert len(keep)<=9
    assert len(list((tmp_path/'sampled_evaluation').glob('*/summary.json')))==19


def test_meta_keeps_final_and_extension_pin(tmp_path):
    solve=tmp_path/'solves/p1_04'
    for i in (2000,4000,8000):put(solve/f'policy_{i:05d}'/'READY.json',dict(iteration=i))
    put(solve/'complete.json',dict(policy=str(solve/'policy_08000')))
    put(solve/'storage_pins.json',dict(policies=['policy_04000']))
    retain_meta(tmp_path)
    assert not (solve/'policy_02000').exists()
    assert (solve/'policy_04000/READY.json').exists()
    assert (solve/'policy_08000/READY.json').exists()
