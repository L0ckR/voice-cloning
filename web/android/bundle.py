"""Package public files only. Generate the same allowlist for the HTTP handler."""

import shutil
import sys
from pathlib import Path

FILES = (
    "app.mjs",
    "style.css",
    "index.html",
    "core.mjs",
    "infer.mjs",
    "vendor/ort.webgpu.min.mjs",
    "vendor/ort-wasm-simd-threaded.asyncify.wasm",
    "vendor/ort-wasm-simd-threaded.asyncify.mjs",
)

root = Path(__file__).resolve().parents[1] / "dist"
work = Path(sys.argv[1])
rows = []
for name in (*FILES, "vendor/LICENSE-ORT"):
    source = root / name
    if not source.is_file() or source.resolve() != source:
        raise SystemExit(f"Missing regular file {name}. Run npm run build in web/.")
    dest = work / "assets" / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)
    if name in FILES:
        rows.append(f'FILES.put("/{name}", {dest.stat().st_size});')
(work / "gen" / "Bundled.java").write_text(
    "package io.lockr.slogweb;\nfinal class Bundled {\n"
    "static final java.util.Map<String, Integer> FILES = new java.util.HashMap<>();\n"
    "static {\n" + "\n".join(rows) + "\n}\n}\n",
    encoding="utf-8",
)
