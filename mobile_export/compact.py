"""Create a Russian-focused, single-voice v1 package from an existing mobile export."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from compact_prefix import compact
from export import manifest

HERE = Path(__file__).resolve().parent
GRAPHS = [
    "vocab.json",
    "merges.txt",
    "prefix.onnx",
    "talker0.onnx",
    "talker1.onnx",
    "talker2.onnx",
    "talker3.onnx",
    "residual.onnx",
    "decoder.onnx",
]


def check_files(source):
    meta = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if meta["format"] != "qwen3-tts-onnx-v1" or meta["sample_rate"] != 24000:
        raise ValueError("Expected a v1 mobile export")
    if sorted(f["name"] for f in meta["files"]) != sorted(GRAPHS):
        raise ValueError("Unexpected package contents")
    for f in meta["files"]:
        path = source / f["name"]
        if path.is_symlink() or path.stat().st_size != f["size"]:
            raise ValueError("Invalid input file")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != f["sha256"]:
                raise ValueError("Input file checksum mismatch")
    return sum(f["size"] for f in meta["files"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--full-ascii", action="store_true")
    parser.add_argument(
        "--diagnostics", type=Path, help="Local synthetic codes from smoke.py"
    )
    args = parser.parse_args()
    source = args.source.resolve()
    target = args.target.resolve()
    if (
        target.exists()
        or target.is_relative_to(HERE.parent)
        or target.is_relative_to(source)
    ):
        parser.error("Choose a fresh output directory outside the repository and input")
    os.umask(0o077)
    before = check_files(source)
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        out = Path(temp) / "bundle"
        out.mkdir()
        compact(source, out / "prefix.onnx", full_ascii=args.full_ascii, check=True)
        cmd = [
            sys.executable,
            str(HERE / "compact_decoder.py"),
            str(source / "decoder.onnx"),
            str(out / "decoder.onnx"),
        ]
        if args.diagnostics:
            cmd.extend(["--diagnostics", str(args.diagnostics)])
        subprocess.run(cmd, check=True)
        for name in GRAPHS:
            if name not in ("prefix.onnx", "decoder.onnx"):
                shutil.copyfile(source / name, out / name)
        manifest(out)
        after = check_files(out)
        if target.exists():
            raise FileExistsError("Output directory already exists")
        out.rename(target)
    print(
        f"Before: {before / 1e6:.2f} MB. After: {after / 1e6:.2f} MB. Saved: {100 * (before - after) / before:.1f}%"
    )


if __name__ == "__main__":
    main()
