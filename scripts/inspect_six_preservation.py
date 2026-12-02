"""Read-only sizing of the two six-ply policies; never loads tensor payloads."""
import json
from scripts.manage_six_g0 import SOURCES, rental, connect, command


def inspect(instance):
    row = rental(instance)
    result = {k: row.get(k) for k in ('id', 'actual_status', 'dph_total', 'disk_space')}
    with connect(row) as c, c.open_sftp() as s:
        source = SOURCES[instance][0]
        # SSH streams metadata without SFTP's small serial reads over WAN.
        meta = json.loads(command(c, 'cat ' + source + '/manifest.json'))
        sizes = {}
        for frame in meta['frames']:
            key = frame['key']
            group = 'average' if isinstance(key, list) and key[0] == 'online_average' else 'other_state'
            for array in frame['arrays'].values():
                if array:
                    sizes[group] = sizes.get(group, 0) + sum(
                        array[k]['bytes'] for k in ('payload', 'scale') if array.get(k))
        result.update(iteration=meta['iteration'], frame_bytes=sizes,
                      files={a.filename: a.st_size for a in s.listdir_attr(source)})
        trace = meta.get('trace_manifest') or {}
        result['trace_summary'] = dict(keys=list(trace), records=len(trace.get('records', [])),
                                       checkpoint=trace.get('checkpoint'))
        result['extra_keys'] = list(meta.get('extra', {}))
        run = '/root/liars_poker/artifacts/pbs_uniform_six_20261129/production_uniform6_fixed10m_20261130'
        result['run_top_level'] = {a.filename: a.st_size for a in s.listdir_attr(run)}
        result['topology_size'] = command(c, 'du -sb ' + run + '/fixed_topology').strip()
        result['free_space'] = command(c, 'df -h /root/liars_poker').strip()
    return result


if __name__ == '__main__':
    for instance in SOURCES:
        try:
            print(json.dumps(inspect(instance)), flush=True)
        except Exception as error:
            print(json.dumps(dict(instance=instance, error=str(error))), flush=True)
