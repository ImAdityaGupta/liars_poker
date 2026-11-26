"""Read-only repair dashboard: live queue, labelled scores and diagnostics."""
import argparse
import json
import time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from plotly.offline import get_plotlyjs

ROOT = Path('artifacts/pbs_repair_20261120')
CANDIDATE = 'learned_gsg_o4096_m2048_v2'
REPORT = Path('docs/experiments/showdown_rank6/2026-11-20_04-20-00_gsg_handoff_repair.md')
PAGE = Path(__file__).with_name('pbs_repair_dashboard.html').read_text(encoding='utf8')


def read(path):
    try:
        return json.loads(path.read_text(encoding='utf8'))
    except (OSError, ValueError):
        return None


def active_workers():
    result = []
    names = (b'run_pbs_repair_diagnostic.py', b'run_pbs_repair_campaign.py',
             b'queue_pbs_repair_overnight.py', b'run_pbs_surrogate_confirmation.py',
             b'diagnose_pbs_repair_runtime.py', b'validate_pbs_repair_lifetimes.py')
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            command = path.read_bytes().split(b'\0')
            scripts = [part for part in command if part.split(b'/')[-1] in names]
            if not scripts:
                continue
            state = (path.parent/'stat').read_text().split(') ', 1)[1].split()[0]
            result.append(dict(pid=int(path.parent.name), script=scripts[0].decode(), state=state))
        except (OSError, ValueError, IndexError):
            pass
    return result


def payload():
    rows = [r for p in (ROOT/'diagnostic').glob('*.json')
            if not p.name.startswith(('topology_', 'smoke_')) and (r := read(p))]
    extra = read(ROOT/'scores.json') or {}
    a011 = read(ROOT/'a011_scores.json') or {}
    scores = {} if 'Workflow smoke' in extra.get('scope', '') else extra.get('scores', {})
    scores = dict(scores, **a011.get('scores', {}))
    queue = read(ROOT/'overnight_queue.json') or {}
    status = read(ROOT/'status.json') or {}
    if queue.get('stage') == 'a011_refined8':
        status = read(Path('artifacts/pbs_surrogate_20261120/confirmation_status.json')) or status
    error = status.get('error') or queue.get('error')
    if queue.get('stage') == 'failed' and status.get('kind') != 'failed':
        status = dict(queue, kind='failed')
    workers = active_workers()
    alive = any(p['state'] not in ('T', 't', 'Z') for p in workers)
    previous_error = None
    if (status.get('kind') == 'failed' and queue.get('stage') not in ('failed', 'complete')
            and queue.get('utc', '') > status.get('utc', '')
            and any(p['pid'] == queue.get('pid') and p['state'] not in ('T', 't', 'Z') for p in workers)):
        previous_error = error
        status = dict(kind='starting', utc=queue['utc'], phase=queue.get('stage'))
        error = None
    folder = ROOT/CANDIDATE
    counts = {op: {str(s): 0 for s in (0, 1)} for op in ('H152', 'GSG_SHORT', 'FRESH_SHORT')}
    for record in (folder/'records').glob('*.json'):
        r = read(record)
        if r and r.get('opponent') in counts:
            counts[r['opponent']][str(r['seat'])] += 1
    phase = queue.get('stage', '')
    if phase in ('failed', 'native_restart'):
        minimum = min(n for seats in counts.values() for n in seats.values())
        phase = queue.get('phase') or ('candidate16' if minimum < 16 else 'candidate32')
    target = 64 if phase in ('candidate64', 'complete') else (32 if phase == 'candidate32' else 16)
    return dict(status=status, queue=queue, phase=phase, alive=alive, workers=workers,
                error=error, previous_error=previous_error, rows=rows, scores=scores, counts=counts, target=target,
                completed=sum(sum(v.values()) for v in counts.values()),
                opening_saved=(folder/'opening_mean.pt.zst').exists(),
                prefixes=sum(1 for _ in (folder/'prefixes').glob('*.pt.zst')),
                server_time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))


def main(port):
    js = get_plotlyjs().encode()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.split('?')[0]
            if path == '/api/state':
                body = json.dumps(payload()).encode(); kind = 'application/json'
            elif path == '/plotly.js':
                body = js; kind = 'application/javascript'
            elif path == '/report':
                body = REPORT.read_bytes(); kind = 'text/plain; charset=utf-8'
            else:
                body = PAGE.encode(); kind = 'text/html; charset=utf-8'
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'max-age=86400' if path == '/plotly.js' else 'no-store')
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass
        def log_message(self, *args):
            pass
    ThreadingHTTPServer(('0.0.0.0', port), Handler).serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=18810)
    main(parser.parse_args().port)
