#!/bin/bash
# Puts the program Cargo built, its models, licences and icon into an app's
# Contents folder: for tools/make_app.sh and mac/Kawarimi.xcodeproj.
set -euo pipefail
contents=${1:?give the Contents folder}
cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$contents/MacOS" "$contents/Resources/models" "$work/Kawarimi.iconset"
cp target/release/kawarimi "$contents/MacOS/kawarimi"
cp models/*.onnx "$contents/Resources/models/"
cp -R LICENSE NOTICE licenses "$contents/Resources/"
for size in 16 32 128 256 512; do
  sips -z $size $size assets/icon-1024.png --out "$work/Kawarimi.iconset/icon_${size}x${size}.png" >/dev/null
  sips -z $((size * 2)) $((size * 2)) assets/icon-1024.png --out "$work/Kawarimi.iconset/icon_${size}x${size}@2x.png" >/dev/null
done
iconutil -c icns "$work/Kawarimi.iconset" -o "$contents/Resources/Kawarimi.icns"
