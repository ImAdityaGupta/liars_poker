"""Stage the already verified active bundle for a host-level transfer."""
import json
import os
from pathlib import Path
import shutil
import signal
out=Path('/root/pbs_active_transfer_20261117');out.mkdir(exist_ok=True)
for name in ('pbs_migration_20261117.tar.zst','pbs_migration_20261117.tar.receipt.json'):
    source=Path('/root')/name;dest=out/name
    if not dest.exists():os.link(source,dest)
shutil.copy2('/root/liars_poker/scripts/migrate_pbs_research_20261117.py',out/'migrate_pbs_research_20261117.py')
# Stop only this task's transfer session; retain its partial destination data.
pid=1274
cmd=Path(f'/proc/{pid}/cmdline')
if cmd.exists() and b'transfer_pbs_workspace_20261117.py' in cmd.read_bytes():os.killpg(pid,signal.SIGTERM)
print(json.dumps(dict(stage=str(out),bytes=(out/'pbs_migration_20261117.tar.zst').stat().st_size)))
