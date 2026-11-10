"""Entry point for the read-only 2v5 meta dashboard."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.showdown_meta_monitor_v2 import main
if __name__ == '__main__':
    main()
