#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir -p "$work/gen"
python3 bundle.py "$work"
java -m jdk.compiler/com.sun.tools.javac.Main -encoding UTF-8 -d "$work" \
    "$work/gen/Bundled.java" src/LocalSite.java tests/ServerTest.java
java -ea -cp "$work" io.lockr.slogweb.ServerTest "$work/assets"
