"""Fetch the reading list into this research folder; never executes remote content."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parent
PAPERS = ROOT / "papers"


def fetch(item):
    path = PAPERS / item["file"]
    if path.resolve().parent != PAPERS.resolve():
        raise ValueError("Invalid destination")
    if path.exists():
        data = path.read_bytes()
        status = "existing"
    else:
        request = urllib.request.Request(item["url"], headers={"User-Agent": "Mozilla/5.0 (research reading list)"})
        with urllib.request.urlopen(request, timeout=45) as response:
            data = response.read()
        if not data.startswith(b"%PDF-") or b"%%EOF" not in data[-65536:]:
            raise ValueError("Response is not a complete PDF")
        path.write_bytes(data)
        status = "downloaded"
    if not data.startswith(b"%PDF-") or b"%%EOF" not in data[-65536:]:
        raise ValueError("Invalid existing PDF")
    return dict(item, status=status, bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                checked_at=datetime.now(timezone.utc).isoformat())


if __name__ == "__main__":
    manifest = json.loads((PAPERS / "manifest.json").read_text(encoding="utf-8"))
    records = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(fetch, item): item for item in manifest}
        for future in as_completed(futures):
            item = futures[future]
            try:
                record = future.result()
                print(f"{record['status']}: {item['file']} ({record['bytes']} bytes)", flush=True)
            except Exception as error:
                record = dict(item, status="error", error=str(error))
                print(f"failed: {item['id']}: {error}", flush=True)
            records.append(record)
    records.sort(key=lambda row: row["file"])
    (PAPERS / "download_receipt.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    if any(row["status"] == "error" for row in records):
        raise SystemExit(1)
