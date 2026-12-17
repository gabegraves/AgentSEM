"""Review saved practice runs locally. No SEM client is created by this service."""

import argparse
import json
import logging
import re
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from .langfuse_export import KEYS, Exporter, spans
from .review_store import Conflict, Store, preview

LOG = logging.getLogger(__name__)
SYNC_ERRORS = (
    httpx.HTTPError,
    OSError,
    KeyError,
    ValueError,
    RuntimeError,
    TypeError,
    sqlite3.Error,
    IndexError,
)
PAGE = Path(__file__).with_name("review.html")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def respond(self, value, status=200, mime="application/json"):
        if mime == "application/json":
            value = json.dumps(value, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(value)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        self.end_headers()
        self.wfile.write(value)

    def handle_api(self, store):
        host = self.headers.get("Host")
        if (
            host
            not in {
                f"{name}:{self.server.server_port}"
                for name in ("127.0.0.1", "localhost")
            }
            or self.headers.get("Origin", "http://" + host) != "http://" + host
        ):
            return self.respond({"error": "Local requests only"}, 403)
        path = urlsplit(self.path).path
        read = self.command == "GET"
        board = PAGE.with_name("board.html")
        if read and path == "/":
            html = PAGE.read_bytes()
            if not board.is_file():
                html = html.replace(b'<a href="/board"', b'<a hidden href="/board"')
            return self.respond(html, mime="text/html; charset=utf-8")
        if read and path == "/board":
            return self.respond(board.read_bytes(), mime="text/html; charset=utf-8")
        if read and path == "/api/board" and PAGE.with_name("board.py").is_file():
            from .board import snapshot

            return self.respond(snapshot(store.root))
        if read and path == "/favicon.ico":
            return self.respond(b"", 204, "image/png")

        def describe(run, full=False):
            return run.describe(
                store.annotation(run.id), store.receipt(run.id).get("url"), full
            )

        if read and path == "/api/traces":
            return self.respond({"traces": [describe(r) for r in store.runs()]})
        m = re.fullmatch(
            r"/api/traces/([0-9a-f]{32})(/annotation|/images/(\d{1,6})/(preview|raw))?",
            path,
        )
        if not m:
            raise FileNotFoundError
        run = next((r for r in store.runs() if r.id == m[1]), None)
        if run is None:
            raise FileNotFoundError
        if read and not m[2]:
            return self.respond(describe(run, True))
        if read and m[3]:
            data = run.image(int(m[3]))
            return self.respond(
                preview(data) if m[4] == "preview" else data, mime="image/png"
            )
        if not read and m[2] == "/annotation":
            n = int(self.headers.get("Content-Length", 0))
            if (
                self.headers.get_content_type() != "application/json"
                or not 0 < n <= 65536
            ):
                raise ValueError
            body = json.loads(self.rfile.read(n))
            if not isinstance(body, dict):
                raise ValueError
            return self.respond(store.save(run, body))
        raise FileNotFoundError

    def do_GET(self):
        try:
            self.handle_api(self.server.store)
        except (FileNotFoundError, IndexError):
            self.respond({"error": "Trace or frame not found"}, 404)
        except Conflict:
            self.respond(
                {"error": "This review changed in another window. Reload to compare."},
                409,
            )
        except (ValueError, TypeError):
            self.respond({"error": "Invalid request"}, 400)
        except (ConnectionResetError, BrokenPipeError):
            pass

    do_PUT = do_GET


def serve(store, port):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.store = store
    return server


def export_loop(store, stop, keys):
    # The durable events and SQLite reviews are the queue. An outage never
    # stalls the instrument or loses an unsent judgment.
    client = None
    try:
        while not stop.is_set():
            try:
                if client is None:
                    client = Exporter(keys)
                for run in store.runs():
                    if stop.is_set():
                        return
                    try:
                        client.sync(store, run)
                    except SYNC_ERRORS as error:
                        # HTTP errors can include signed object-store URLs.
                        status = (
                            error.response.status_code
                            if isinstance(error, httpx.HTTPStatusError)
                            else ""
                        )
                        LOG.error(
                            "Sync pending %s (%s %s)",
                            run.id,
                            type(error).__name__,
                            status,
                        )
            except SYNC_ERRORS as error:
                LOG.error("Export unavailable (%s), will retry", type(error).__name__)
            stop.wait(5)
    finally:
        if client:
            client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--port", type=int, default=8732)
    parser.add_argument(
        "--langfuse", action="store_true", help="Sync to the local Langfuse service"
    )
    parser.add_argument("--keys", type=Path, default=KEYS)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check all events and media without publishing or serving",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    store = Store(args.root)
    if args.dry_run:
        for run in store.runs():
            print(
                run.id,
                len(list(spans(run, 0, lambda *_: "png"))),
                run.summary["outcome"],
            )
        return
    stop = threading.Event()
    with serve(store, args.port) as server:
        if args.langfuse:
            threading.Thread(
                target=export_loop, args=(store, stop, args.keys), daemon=True
            ).start()
        LOG.info("Review at http://127.0.0.1:%s", server.server_port)
        try:
            server.serve_forever()
        finally:
            stop.set()


if __name__ == "__main__":
    main()
