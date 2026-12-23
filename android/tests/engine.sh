#!/usr/bin/env bash
# Run from any directory with the JVM ONNX Runtime JAR for this host and org.json.
set -euo pipefail
if (( $# != 3 )); then
    echo "Usage: $0 MODEL_DIRECTORY ONNXRUNTIME_JAR JSON_JAR" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/.." && pwd)
src="$root/app/src/main/java/io/lockr/voice"
out=$(mktemp -d)
trap 'rm -rf -- "$out"' EXIT
cp="$2:$3"
java -m jdk.compiler/com.sun.tools.javac.Main -encoding UTF-8 -cp "$cp" -d "$out" \
    "$src/QwenTokenizer.java" "$src/VoiceEngine.java" "$root/tests/EngineSmoke.java"
java -Xmx128m -cp "$out:$cp" io.lockr.voice.EngineSmoke "$1"
