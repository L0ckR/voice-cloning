#!/usr/bin/env bash
# Linux x86_64, JDK 17+ and Python 3. No private model files are packaged.
set -euo pipefail
cd "$(dirname "$0")"
cache=${SLOG_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/slog}
mkdir -p "$cache" build
cache=$(realpath "$cache")
work=$(mktemp -d "$cache/work.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir -p "$work"/{classes,gen,dex}

fetch() {
    local url=$1 file=$2 sha=$3
    if ! test -f "$file"; then
        curl --fail --location --retry 3 "$url" -o "$work/download"
        echo "$sha  $work/download" | sha256sum -c -
        mv "$work/download" "$file"
    fi
    echo "$sha  $file" | sha256sum -c -
}

if [[ -n "${ANDROID_HOME:-}" ]]; then
    bt="$ANDROID_HOME/build-tools/35.0.1"
    platform="$ANDROID_HOME/platforms/android-35/android.jar"
else
    sdk=https://dl.google.com/android/repository
    fetch "$sdk/build-tools_r35.0.1_linux.zip" "$cache/tools.zip" 5993499f3229a021b89f87088c57242aeefaa62316bf3d69da7de40bfd5350f1
    fetch "$sdk/platform-35_r02.zip" "$cache/platform.zip" 0988cacad01b38a18a47bac14a0695f246bc76c1b06c0eeb8eb0dc825ab0c8e0
    bt="$cache/tools/android-15"
    platform="$cache/platform/android-35/android.jar"
    [[ -x "$bt/d8" ]] || unzip -qo "$cache/tools.zip" -d "$cache/tools"
    [[ -e "$platform" ]] || unzip -qo "$cache/platform.zip" -d "$cache/platform"
fi
python3 bundle.py "$work"
"$bt/aapt2" compile --dir res -o "$work/res.zip"
"$bt/aapt2" link -I "$platform" --manifest AndroidManifest.xml --java "$work/gen" -A "$work/assets" \
    -o "$work/unsigned.apk" "$work/res.zip"
java -m jdk.compiler/com.sun.tools.javac.Main -Xlint:-options -source 8 -target 8 \
    -bootclasspath "$platform:$bt/core-lambda-stubs.jar" -encoding UTF-8 \
    -d "$work/classes" src/*.java "$work/gen/Bundled.java" "$work/gen/io/lockr/slogweb/R.java"
java -m jdk.jartool/sun.tools.jar.Main --create --file "$work/app.jar" -C "$work/classes" .
"$bt/d8" --min-api 26 --release --lib "$platform" --output "$work/dex" "$work/app.jar"
python3 - "$work" <<'ZIP'
import pathlib, sys, zipfile
base = pathlib.Path(sys.argv[1])
with zipfile.ZipFile(base / 'unsigned.apk', 'a') as apk:
    apk.write(base / 'dex' / 'classes.dex', 'classes.dex', zipfile.ZIP_DEFLATED)
ZIP
"$bt/zipalign" -P 16 -f 4 "$work/unsigned.apk" "$work/aligned.apk"
key="$cache/debug.keystore"
if [[ ! -f "$key" ]]; then
    keytool -genkeypair -keystore "$key" -storepass android -keypass android \
        -alias androiddebugkey -keyalg RSA -keysize 2048 -validity 10000 \
        -dname "CN=Android Debug,O=Local,C=US"
    chmod 600 "$key"
fi
out=build/Slog-WebGPU.apk
"$bt/apksigner" sign --ks "$key" --ks-pass pass:android --out "$out" "$work/aligned.apk"
"$bt/apksigner" verify --verbose "$out"
"$bt/zipalign" -P 16 -c 4 "$out"
sha256sum "$out"
