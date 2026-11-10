"""Download the selected rho archive with bounded memory and resumable ranges."""
import json
from pathlib import Path
import transfer_cfr69_completed_archive as transfer

if __name__ == '__main__':
    transfer.OUT = transfer.ROOT/'artifacts/cfr69_rho_archive_20261029'
    transfer.OUT.mkdir(parents=True, exist_ok=True)
    meta=json.loads((transfer.ROOT/'docs/data/rho_archive_result_20261029.json').read_text())
    transfer.save(transfer.OUT/'index.json', {'bundles': [dict(
        archive=meta['archive'], bytes=meta['archive_bytes'], sha256=meta['sha256'])]})
    transfer.download(workers=2, reserve_gib=10, limit_gib=4)
