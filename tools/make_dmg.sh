#!/bin/bash
# Builds the download, target/Kawarimi-VERSION-apple-silicon.dmg: the app and
# a link to Applications to drag it onto.
#
#   tools/make_dmg.sh                       for trying out, not for others
#   KAWARIMI_TEAM=ID KAWARIMI_DEVELOPER_ID=1 KAWARIMI_NOTARY=NAME tools/make_dmg.sh
#                                           signed, and checked by Apple
#
# NAME is where the keychain holds the Apple sign-in for Apple's check. Save
# it once, with an app-specific password typed when it asks:
#   xcrun notarytool store-credentials NAME --apple-id EMAIL --team-id ID
set -euo pipefail
cd "$(dirname "$0")/.."
# Keep this computer's folder names out of the program.
export RUSTFLAGS="--remap-path-prefix=$HOME=~ ${RUSTFLAGS:-}"
tools/make_app.sh
version=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
dmg=target/Kawarimi-$version-apple-silicon.dmg
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp -R target/Kawarimi.app "$work/"
ln -s /Applications "$work/Applications"
rm -f "$dmg"
hdiutil create -quiet -volname Kawarimi -srcfolder "$work" -format UDZO "$dmg"
hdiutil verify -quiet "$dmg"
if [ -n "${KAWARIMI_NOTARY:-}" ]; then
  # Xcode may keep the certificate with Apple rather than on this Mac. The .dmg
  # then goes unsigned, which is fine: Apple checks it and the signed app inside.
  if security find-identity -v -p codesigning | grep -q "Developer ID Application"; then
    codesign --sign "Developer ID Application" --timestamp "$dmg"
  fi
  # notarytool can succeed when Apple says no; stapling then fails.
  xcrun notarytool submit "$dmg" --keychain-profile "$KAWARIMI_NOTARY" --wait
  xcrun stapler staple "$dmg"
  xcrun stapler validate "$dmg"
  spctl --assess --type execute --verbose target/Kawarimi.app
fi
echo "Built $dmg"
