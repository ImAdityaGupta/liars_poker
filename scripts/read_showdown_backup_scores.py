"""Read small evaluation records from verified archives without extracting policies."""
import json
from pathlib import Path
import tarfile
import zstandard as zstd


def main():
    base=Path('artifacts/showdown_compact_backup_20261103')
    result={}
    for role in ('forks','meta'):
        selected={}
        with (base/role/f'{role}.tar.zst').open('rb') as source:
            with zstd.ZstdDecompressor().stream_reader(source) as stream:
                with tarfile.open(fileobj=stream,mode='r|') as archive:
                    for member in archive:
                        name=member.name
                        wanted=(role=='forks' and ('/4v5-control/' in name or '/5v4-hybrid/' in name)
                                and '/sampled_evaluation/' in name and name.endswith('/summary.json'))
                        wanted= wanted or (role=='meta' and name.endswith('.json') and
                            any(key in name for key in ('comparison','evaluation','score','diagnostic')))
                        if wanted and member.isfile() and member.size<2_000_000:
                            with archive.extractfile(member) as f:
                                selected[name]=json.load(f)
        result[role]=selected
    path=Path('docs/data/showdown_archived_scores_20261103.json')
    path.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({role:list(rows) for role,rows in result.items()},indent=2))


if __name__=='__main__':main()
