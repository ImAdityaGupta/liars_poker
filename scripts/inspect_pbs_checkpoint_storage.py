"""Read-only, credential-free storage options for the selected 5090."""
import json
from scripts.cfr69_machine_benchmark_vast import call,rows


def main():
    instance=next(r for r in rows(call('show','instances')) if int(r['id'])==63232151)
    keys=('id','machine_id','actual_status','gpu_name','dph_total','disk_space','disk_usage','ssh_host','ssh_port','public_ipaddr')
    print(json.dumps({'instance':{k:instance.get(k) for k in keys}}),flush=True)
    machine=instance['machine_id']
    for kind in ('offers','volumes'):
        result=rows(call('search',kind,f'machine_id={machine}', '--storage',400,'--limit',10))
        fields=('id','machine_id','gpu_name','num_gpus','rentable','rented','dph_total','dph_storage','storage_cost','disk_space','disk_bw','cpu_ram','cpu_cores_effective')
        print(json.dumps({kind:[{k:r.get(k) for k in fields} for r in result]}),flush=True)


if __name__=='__main__':main()
