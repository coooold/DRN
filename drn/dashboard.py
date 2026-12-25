"""Local, in-memory progress. HTTP handlers cannot initiate writes."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT = 8765
snapshot = b"{}"


def update(data):
    global snapshot
    snapshot = json.dumps(data, allow_nan=False).encode()


def start(port=PORT, page=None):
    server = ThreadingHTTPServer(("127.0.0.1", port), Page)
    server.page = page or Path(__file__).with_suffix(".html")
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    return worker


class Page(BaseHTTPRequestHandler):
    timeout = 8

    def log_message(self, *args):
        pass

    def do_GET(self):
        port = self.server.server_port
        if self.headers.get("Host") not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
            return self.send_error(403)
        if self.path == "/api":
            body, kind = snapshot, "application/json"
        elif self.path == "/":
            body, kind = self.server.page.read_bytes(), "text/html"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    from .clear_run import main

    main([])
