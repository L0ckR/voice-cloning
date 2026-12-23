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
fetch https://repo.maven.apache.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/1.22.0/onnxruntime-android-1.22.0.aar \
    "$cache/runtime.aar" 04a4617a9c797cf49225595e45b5546081cb34c86ac817581141577d3b7dbfe2
unzip -qo "$cache/runtime.aar" classes.jar 'jni/arm64-v8a/*' 'jni/x86_64/*' -d "$work"
src=app/src/main
"$bt/aapt2" compile --dir "$src/res" -o "$work/res.zip"
"$bt/aapt2" link -I "$platform" --manifest "$src/AndroidManifest.xml" --java "$work/gen" \
    -o "$work/unsigned.apk" "$work/res.zip"
mapfile -d '' sources < <(find "$src/java" "$work/gen" -name '*.java' -print0)
java -m jdk.compiler/com.sun.tools.javac.Main -Xlint:-options -source 8 -target 8 -bootclasspath "$platform:$bt/core-lambda-stubs.jar" -encoding UTF-8 \
    -cp "$platform:$work/classes.jar" -d "$work/classes" "${sources[@]}"
java -m jdk.jartool/sun.tools.jar.Main --create --file "$work/app.jar" -C "$work/classes" .
"$bt/d8" --min-api 26 --release --lib "$platform" --output "$work/dex" "$work/app.jar" "$work/classes.jar"
python3 - "$work" <<'PY'
import pathlib, sys, zipfile
base = pathlib.Path(sys.argv[1])
with zipfile.ZipFile(base / 'unsigned.apk', 'a') as apk:
    for dex in sorted((base / 'dex').glob('classes*.dex')):
        apk.write(dex, dex.name, zipfile.ZIP_DEFLATED)
    for lib in sorted((base / 'jni').glob('*/*.so')):
        apk.write(lib, 'lib/' + lib.parent.name + '/' + lib.name)
PY
"$bt/zipalign" -P 16 -f 4 "$work/unsigned.apk" "$work/aligned.apk"
key="$cache/debug.keystore"
if [[ ! -f "$key" ]]; then
    keytool -genkeypair -keystore "$key" -storepass android -keypass android \
        -alias androiddebugkey -keyalg RSA -keysize 2048 -validity 10000 \
        -dname "CN=Android Debug,O=Local,C=US"
    chmod 600 "$key"
fi
out=build/Slog-v1.apk
"$bt/apksigner" sign --ks "$key" --ks-pass pass:android --out "$out" "$work/aligned.apk"
"$bt/apksigner" verify --verbose "$out"
"$bt/zipalign" -P 16 -c 4 "$out"
sha256sum "$out"
