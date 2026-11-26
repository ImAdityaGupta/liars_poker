"""One-time, checked validation-only source revision; retain the original receipt."""
import hashlib
import json
from pathlib import Path


def main():
    out = Path('artifacts/pbs_recursive_matches_20261118')
    manifest_path = out/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    filename = 'run_pbs_recursive_matches.py'
    old_sha = manifest['source_sha256'][filename]
    previous = (out/'source'/old_sha/filename).read_bytes()
    assert hashlib.sha256(previous).hexdigest() == old_sha
    revised = (Path('scripts')/filename).read_bytes()
    # Compare everything other than this exact validator addition and call site.
    text = revised.decode().replace('\r\n', '\n')
    begin = text.index('def validate_score(score):')
    end = text.index('def import_saved(', begin)
    restored = text[:begin]+text[end:]
    restored = restored.replace('                    validate_score(score)\n',
        "                    assert np.isfinite(score['score']) and 0<=score['score']<=1\n"
        "                    assert np.isfinite(score['controls']).all()\n")
    assert restored == previous.decode().replace('\r\n', '\n'), 'Unexpected runner change'
    for name, digest in manifest['source_sha256'].items():
        if name != filename:
            assert hashlib.sha256((Path('scripts')/name).read_bytes()).hexdigest() == digest, name
    backup = out/'manifest_before_score_tolerance.json'
    assert not backup.exists(), 'Migration already applied; inspect before retrying'
    backup.write_bytes(manifest_path.read_bytes())
    new_sha = hashlib.sha256(revised).hexdigest()
    manifest['source_sha256'][filename] = new_sha
    tmp = manifest_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(manifest, indent=2)); tmp.replace(manifest_path)
    receipt = dict(old_sha256=old_sha, new_sha256=new_sha,
        reason='Raw score 1.0000000000000002; tolerate float64 roundoff only, keep original estimate',
        unchanged='policy, attacker, scoring calculation, controls, seeds, existing records')
    (out/'score_validation_revision.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
