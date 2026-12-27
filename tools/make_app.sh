#!/bin/bash
# Builds target/Kawarimi.app: the program, its models and its icon, signed
# for this Mac only. Copy it to /Applications to keep it.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v cargo >/dev/null || source "$HOME/.cargo/env"
cargo build --release -p kawarimi-app
version=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
app=target/Kawarimi.app
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

rm -rf "$app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources/models" "$work/Kawarimi.iconset"
cp target/release/kawarimi "$app/Contents/MacOS/kawarimi"
cp models/*.onnx "$app/Contents/Resources/models/"
cp -R LICENSE NOTICE licenses "$app/Contents/Resources/"

sips -s format png assets/icon.svg --out "$work/icon.png" >/dev/null
for size in 16 32 128 256 512; do
  sips -z $size $size "$work/icon.png" --out "$work/Kawarimi.iconset/icon_${size}x${size}.png" >/dev/null
  sips -z $((size * 2)) $((size * 2)) "$work/icon.png" --out "$work/Kawarimi.iconset/icon_${size}x${size}@2x.png" >/dev/null
done
iconutil -c icns "$work/Kawarimi.iconset" -o "$app/Contents/Resources/Kawarimi.icns"

cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Kawarimi</string>
  <key>CFBundleDisplayName</key><string>Kawarimi</string>
  <key>CFBundleIdentifier</key><string>local.kawarimi</string>
  <key>CFBundleExecutable</key><string>kawarimi</string>
  <key>CFBundleIconFile</key><string>Kawarimi</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>${version:-0.1.0}</string>
  <key>LSMinimumSystemVersion</key><string>13.4</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.video</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSCameraUsageDescription</key>
  <string>Kawarimi draws its effects over your camera picture. Video never leaves this Mac.</string>
</dict>
</plist>
PLIST
plutil -lint "$app/Contents/Info.plist"
codesign --force --sign - "$app"
codesign --verify --strict "$app"
echo "Built $app"
