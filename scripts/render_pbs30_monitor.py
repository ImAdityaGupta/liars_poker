"""Render exactly the HTML served by the monitor for frontend regression tests."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.monitor_pbs30 import HTML
sys.stdout.buffer.write(HTML.encode('utf-8'))
