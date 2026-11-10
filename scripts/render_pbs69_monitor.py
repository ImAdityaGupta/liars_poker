from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.monitor_pbs69 import monitor
Path('artifacts/pbs69_20261105/dashboard_check.html').write_text(monitor.HTML,encoding='utf-8')
