#!/bin/bash
# Builds the download, target/Kawarimi-VERSION-apple-silicon.dmg: the app and
# a link to Applications to drag it onto.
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
echo "Built $dmg"
