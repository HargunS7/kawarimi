#!/bin/bash
# Builds target/Kawarimi.app. Copy it to /Applications to use its camera:
# macOS installs a camera only from there.
#
#   tools/make_app.sh                       for this Mac, without the camera
#   KAWARIMI_TEAM=ID tools/make_app.sh      for this Mac, with the camera
#   KAWARIMI_TEAM=ID KAWARIMI_DEVELOPER_ID=1 tools/make_app.sh
#                                           for others' Macs, to be notarized
#
# ID is a paid Apple developer team that Xcode is signed in to; Xcode makes
# the identifiers, profiles and certificates it needs.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v cargo >/dev/null || source "$HOME/.cargo/env"
cargo build --release -p kawarimi-app
version=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
app=target/Kawarimi.app
rm -rf "$app"

if [ -z "${KAWARIMI_TEAM:-}" ]; then
  tools/app_contents.sh "$app/Contents"
  sed -e 's/\$(PRODUCT_BUNDLE_IDENTIFIER)/local.kawarimi/' -e 's/\$(EXECUTABLE_NAME)/kawarimi/' \
    -e "s/\$(MARKETING_VERSION)/$version/" -e "s/\$(CURRENT_PROJECT_VERSION)/$version/" mac/Info.plist > "$app/Contents/Info.plist"
  plutil -lint "$app/Contents/Info.plist"
  codesign --force --sign - "$app"
else
  # macOS replaces an installed camera when the build number has changed.
  archive=target/mac/Kawarimi.xcarchive
  rm -rf "$archive" target/mac/export
  xcodebuild -quiet -project mac/Kawarimi.xcodeproj -scheme Kawarimi -configuration Release \
    -derivedDataPath target/mac/derived -archivePath "$archive" -destination 'generic/platform=macOS' \
    -allowProvisioningUpdates DEVELOPMENT_TEAM="$KAWARIMI_TEAM" \
    MARKETING_VERSION="$version" CURRENT_PROJECT_VERSION="$(date -u +%Y%m%d.%H%M)" archive
  if [ -n "${KAWARIMI_DEVELOPER_ID:-}" ]; then
    cat > target/mac/export.plist <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>method</key><string>developer-id</string>
  <key>signingStyle</key><string>automatic</string>
  <key>teamID</key><string>$KAWARIMI_TEAM</string>
</dict>
</plist>
PLIST
    xcodebuild -quiet -exportArchive -archivePath "$archive" -exportOptionsPlist target/mac/export.plist \
      -exportPath target/mac/export -allowProvisioningUpdates
    ditto target/mac/export/Kawarimi.app "$app"
  else
    ditto "$archive/Products/Applications/Kawarimi.app" "$app"
  fi
fi
codesign --verify --deep --strict "$app"
echo "Built $app"
