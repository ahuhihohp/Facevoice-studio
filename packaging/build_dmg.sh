#!/bin/bash
# Tạo bộ cài .dmg từ dist/FaceVoice Studio.app (chạy trên macOS)
set -euo pipefail
VERSION="${APP_VERSION:-1.0.0}"
APP="dist/FaceVoice Studio.app"
OUT="dist/FaceVoiceStudio-${VERSION}-macOS-${ARCH_LABEL:-AppleSilicon}.dmg"
# ký ad-hoc để macOS chạy được trên Apple Silicon / ad-hoc signature (required on Apple Silicon)
codesign --force --deep --sign - --entitlements packaging/entitlements.plist "$APP"
codesign --verify --deep --strict "$APP"
STAGE=$(mktemp -d)
cp -R "$APP" "$STAGE/"
ln -s /Applications "$STAGE/Applications"
cp packaging/CAI-DAT-INSTALL.txt "$STAGE/"
hdiutil create -volname "FaceVoice Studio" -srcfolder "$STAGE" -ov -format UDZO "$OUT"
echo "$OUT"
