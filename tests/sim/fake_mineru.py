"""Fake MinerU API for tests/sim, with the two behaviours that matter to llama-swap (read off MinerU
3.1.0, mineru/cli/fast_api.py): POST /file_parse keeps its request open until the parse is done,
POST /tasks returns 202 at once and parses in the background. `secs` comes from the X-Secs header."""
import json
import os
import signal
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

port, name = int(sys.argv[1]), sys.argv[2]
EVENTS = os.environ["SIM_EVENTS"]
tasks = {}


def event(what, tag=""):
    with open(EVENTS, "a") as f:
        f.write(json.dumps({"t": time.time(), "model": name, "event": what, "tag": tag}) + "\n")


def parse(tid, secs):
    event("begin", "parse")
    time.sleep(secs)
    tasks[tid] = "completed"
    event("end", "parse")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            return self.reply(200, {"status": "healthy"})
        tid = self.path.split("/")[2] if self.path.startswith("/tasks/") else None
        if tid not in tasks:
            return self.reply(404, {"detail": f"not found: {self.path}"})
        self.reply(200, {"status": tasks[tid]})

    def do_POST(self):
        left = size = int(self.headers.get("Content-Length") or 0)
        while left:
            left -= len(self.rfile.read(min(left, 1 << 20)))
        tid, secs = str(uuid.uuid4()), float(self.headers.get("X-Secs", 0))
        tasks[tid] = "processing"
        if self.path == "/file_parse":
            parse(tid, secs)
            return self.reply(200, {"task_id": tid, "bytes": size})
        threading.Thread(target=parse, args=(tid, secs), daemon=True).start()
        # Like FastAPI's request.url_for: absolute, built from the Host header.
        self.reply(202, {"task_id": tid, "status_url": f"http://{self.headers['Host']}/tasks/{tid}"})


signal.signal(signal.SIGTERM, lambda *a: (event("stopped"), os._exit(0)))
event("started")
ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
