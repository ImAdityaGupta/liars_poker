"""Read-only SSH transport check for stopped GPU A; no lifecycle operations."""
import argparse
import json
from pathlib import Path
import socket
import time

ENDPOINTS = [("direct", "175.155.64.241", 19239),
             ("proxy", "ssh7.vast.ai", 39150)]


def main(banner_only):
    for label, host, port in ENDPOINTS:
        row = dict(endpoint=label, host=host, port=port)
        started = time.monotonic()
        try:
            with socket.create_connection((host, port), timeout=8) as sock:
                sock.settimeout(8)
                row["tcp_connected"] = True
                banner = sock.recv(256)
                row["banner"] = banner.decode("ascii", errors="replace").strip()
        except Exception as exc:
            row["transport_error"] = f"{type(exc).__name__}: {exc}"
        row["seconds"] = round(time.monotonic()-started, 2)
        if not banner_only and row.get("banner", "").startswith("SSH-"):
            import paramiko
            client = paramiko.SSHClient()
            client.load_system_host_keys()
            client.set_missing_host_key_policy(paramiko.RejectPolicy())
            try:
                client.connect(host, port=port, username="root",
                    key_filename=str(Path.home()/".ssh/arena_key"),
                    look_for_keys=False, allow_agent=False,
                    timeout=10, banner_timeout=10, auth_timeout=10)
                _, stdout, stderr = client.exec_command(
                    "pwd; df -h /; pgrep -af python; "
                    "du -h --max-depth=1 /root/liars_poker/artifacts", timeout=30)
                row["inventory"] = stdout.read().decode(errors="replace")
                row["stderr"] = stderr.read().decode(errors="replace")
                row["authenticated"] = True
            except Exception as exc:
                row["ssh_error"] = f"{type(exc).__name__}: {exc}"
            finally:
                client.close()
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--banner-only", action="store_true")
    main(parser.parse_args().banner_only)
