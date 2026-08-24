"""
Fraud triage agent: a long-running agent deployment for the debit-card demo.

Serves a small HTTP API on port 8080 (KServe readiness probes it) and logs a
triage heartbeat once per second, so the deployment produces a steady live-log
stream and an archive on every stop, restart, or scale-to-zero.

Endpoints:
    GET  /            -> agent status JSON
    POST /triage      -> {"amount": <float>} -> triage verdict JSON
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = 8080
AMOUNT_REVIEW_THRESHOLD = 500.0

started_at = time.time()
triaged = 0
lock = threading.Lock()


def heartbeat():
    while True:
        with lock:
            count = triaged
        uptime = int(time.time() - started_at)
        print(f"triage heartbeat: uptime={uptime}s cases={count}", flush=True)
        time.sleep(1)


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        with lock:
            count = triaged
        self._send(200, {"agent": "fraud_triage", "status": "ready", "cases": count})

    def do_POST(self):
        global triaged
        length = int(self.headers.get("Content-Length", 0))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
            amount = float(payload.get("amount", 0.0))
        except (ValueError, json.JSONDecodeError):
            self._send(400, {"error": "expected JSON with a numeric 'amount'"})
            return
        verdict = "review" if amount >= AMOUNT_REVIEW_THRESHOLD else "clear"
        with lock:
            triaged += 1
        print(f"triage case: amount={amount:.2f} verdict={verdict}", flush=True)
        self._send(200, {"verdict": verdict, "amount": amount})

    def log_message(self, fmt, *args):
        print("http: " + fmt % args, flush=True)


def main():
    threading.Thread(target=heartbeat, daemon=True).start()
    print(f"fraud triage agent listening on :{PORT}", flush=True)
    ThreadingHTTPServer(("", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
