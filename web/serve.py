"""Serve only the bundled UI on loopback. Model files stay outside this tree."""

import argparse
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import ClassVar

ROOT = Path(__file__).resolve().with_name("dist")


class Static(SimpleHTTPRequestHandler):
    extensions_map: ClassVar = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".mjs": "text/javascript",
        ".wasm": "application/wasm",
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def send_head(self):
        if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
            return self.send_error(403)
        if self.path not in {
            "/",
            "/index.html",
            "/app.mjs",
            "/style.css",
            "/core.mjs",
            "/infer.mjs",
            "/vendor/ort.webgpu.min.mjs",
            "/vendor/ort-wasm-simd-threaded.asyncify.wasm",
            "/vendor/ort-wasm-simd-threaded.asyncify.mjs",
        }:
            return self.send_error(404)
        return super().send_head()

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; "
            "worker-src 'self' blob:; connect-src 'self'; style-src 'self'; "
            "img-src data:; media-src blob:; frame-ancestors 'none'",
        )
        super().end_headers()

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not (ROOT / "index.html").is_file():
        parser.error("Build dist first with npm run build.")
    with ThreadingHTTPServer(("127.0.0.1", args.port), Static) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
