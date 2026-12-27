#!/bin/bash
# Compiles the camera extension into target/mac, ready to be signed and put in
# the app at Contents/Library/SystemExtensions.
#
#   mac/build_camera.sh TEAM_ID
set -euo pipefail
cd "$(dirname "$0")/.."
team=${1:?give your Apple developer team id}
id=io.github.hargunS7.kawarimi.camera
version=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
out=target/mac/$id.systemextension
rm -rf "$out"
mkdir -p "$out/Contents/MacOS"
xcrun swiftc -O -target arm64-apple-macos13.4 mac/camera/main.swift -o "$out/Contents/MacOS/$id"
cat > "$out/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Kawarimi Camera</string>
  <key>CFBundleDisplayName</key><string>Kawarimi Camera</string>
  <key>CFBundleIdentifier</key><string>$id</string>
  <key>CFBundleExecutable</key><string>$id</string>
  <key>CFBundlePackageType</key><string>SYSX</string>
  <key>CFBundleShortVersionString</key><string>$version</string>
  <key>CFBundleVersion</key><string>$version</string>
  <key>LSMinimumSystemVersion</key><string>13.4</string>
  <key>NSSystemExtensionUsageDescription</key><string>Lets video call apps see Kawarimi's picture.</string>
  <key>CMIOExtension</key>
  <dict>
    <key>CMIOExtensionMachServiceName</key><string>$team.io.github.hargunS7.kawarimi.camera</string>
  </dict>
</dict>
</plist>
PLIST
# What it is allowed to do, filled in for this team, for signing.
cat > target/mac/camera.entitlements <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>com.apple.security.app-sandbox</key><true/>
  <key>com.apple.security.application-groups</key>
  <array><string>$team.io.github.hargunS7.kawarimi</string></array>
</dict>
</plist>
PLIST
plutil -lint "$out/Contents/Info.plist" target/mac/camera.entitlements
echo "Built $out"
