"""Compact, read-only report and portable receipt for the speed follow-up."""
import json
from scripts.pbs_six_common import OUT,atomic


def main():
    result={}
    for name in ('speed_full_comparison','speed_full_async_comparison','speed_full_pinned_comparison',
                 'speed_storage_exact','fast_growth_recovery','async_growth_recovery','pinned_growth_recovery',
                 'selection_speed_exact','selection_speed_nonzero','async_speed_decision','pinned_speed_decision','speed_deployed'):
        path=OUT/f'{name}.json'
        if path.exists():result[name]=json.loads(path.read_text())
    result['raw_children']=[]
    for path in sorted(OUT.glob('grown_batch_profile_raw_stages16_bucketed_bulk_parentfence_faststorage*.json')):
        row=json.loads(path.read_text());result['raw_children'].append({k:row[k] for k in ('raw_limit','seconds','state_gib','gpu_allocated_gib','all_child_raw_upper_gib','child_batches','groups_total')})
    folder=OUT/'production_uniform6_10m_v1'
    status=json.loads((folder/'status.json').read_text())
    result['production']={k:v for k,v in status.items() if k not in ('average','current')}
    atomic(OUT/'speed_followup_receipt.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
