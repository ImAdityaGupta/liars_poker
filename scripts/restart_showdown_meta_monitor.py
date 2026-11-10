"""Restart only the read-only monitor, leaving the meta worker untouched."""
from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
meta=ROOT/'artifacts/showdown_2v5_meta_20261031'
subprocess.run(['tmux','kill-session','-t','=showdown_meta_monitor'],check=True)
subprocess.run(['tmux','new-session','-d','-s','showdown_meta_monitor',sys.executable,'-u',
                'scripts/monitor_showdown_four_meta.py','--root',str(meta),'--port','18807'],cwd=ROOT,check=True)
print('Read-only meta monitor restarted.')
