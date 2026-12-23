#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
java -m jdk.compiler/com.sun.tools.javac.Main -encoding UTF-8 -d "$tmp" \
    app/src/main/java/io/lockr/voice/{TextInput,WaveFile}.java tests/TextWaveTest.java
java -ea -cp "$tmp" io.lockr.voice.TextWaveTest
