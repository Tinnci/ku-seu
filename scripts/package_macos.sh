#!/usr/bin/env bash
# package_macos.sh — Build self-contained macOS arm64 release artifacts for ku-seu:
#   1. Bundles libonnxruntime.1.dylib into ku-seu[-dev].vst3/Contents/Frameworks/
#      and rewrites install names via install_name_tool (zero Homebrew dependency!).
#   2. Enforces otool -L gate (fails if any /opt/homebrew or /usr/local dylib remains).
#   3. Code-signs dylib, VST3 bundle, CLI & preview binary (Developer ID or ad-hoc fallback).
#   4. Builds native macOS .pkg installer (pkgbuild + productbuild) AND portable .tar.gz + install.sh.
#   5. Emits SHA256SUMS.txt.
set -euo pipefail

TAG="${1:?Usage: $0 <tag> <bundle_name> <version> [out_dir]}"
BUNDLE_NAME="${2:?Missing bundle_name (ku-seu or ku-seu-dev)}"
VERSION="${3:?Missing numeric/semver version}"
OUT_DIR="${4:-dist_release}"

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "${REPO_ROOT}"

SIGN_ID="${APPLE_SIGNING_IDENTITY:-}"
INSTALLER_SIGN_ID="${APPLE_INSTALLER_IDENTITY:-}"

SRC_VST3="build/VST3/Release/${BUNDLE_NAME}.vst3"
SRC_CLI="build/kuseu-cli"
SRC_UI="build/bin/Release/kuseu_ui_preview"
SRC_AMXD="ableton/ku-seu-panel.amxd"

[[ -d "${SRC_VST3}" ]] || { echo "ERROR: Missing ${SRC_VST3}"; exit 1; }
[[ -x "${SRC_CLI}" ]]  || { echo "ERROR: Missing ${SRC_CLI}"; exit 1; }

rm -rf "${OUT_DIR}"
STAGE="${OUT_DIR}/${BUNDLE_NAME}-${TAG}-macos-arm64"
mkdir -p "${STAGE}"

cp -R "${SRC_VST3}" "${STAGE}/${BUNDLE_NAME}.vst3"
cp "${SRC_CLI}" "${STAGE}/kuseu-cli"
[[ -x "${SRC_UI}" ]] && cp "${SRC_UI}" "${STAGE}/kuseu_ui_preview"
[[ -f "${SRC_AMXD}" ]] && cp "${SRC_AMXD}" "${STAGE}/ku-seu-panel.amxd"
cp LICENSE THIRD_PARTY_NOTICES.md README.md CHANGELOG.md "${STAGE}/"

# 1. Bundle libonnxruntime.1.dylib inside VST3/Contents/Frameworks for 100% zero-Homebrew portability
VST3_BIN="${STAGE}/${BUNDLE_NAME}.vst3/Contents/MacOS/${BUNDLE_NAME}"
ORT_DEP="$(otool -L "${VST3_BIN}" | awk '/libonnxruntime/{print $1; exit}')"

sign_bin() {
  local target="$1"
  if [[ -n "${SIGN_ID}" ]]; then
    codesign --force --options runtime --timestamp --sign "${SIGN_ID}" "${target}"
  else
    codesign --force --sign - "${target}"
  fi
}

if [[ -n "${ORT_DEP}" && -f "${ORT_DEP}" ]]; then
  FW_DIR="${STAGE}/${BUNDLE_NAME}.vst3/Contents/Frameworks"
  mkdir -p "${FW_DIR}"
  cp -L "${ORT_DEP}" "${FW_DIR}/libonnxruntime.1.dylib"
  chmod 755 "${FW_DIR}/libonnxruntime.1.dylib"
  install_name_tool -id "@loader_path/../Frameworks/libonnxruntime.1.dylib" "${FW_DIR}/libonnxruntime.1.dylib"
  install_name_tool -change "${ORT_DEP}" "@loader_path/../Frameworks/libonnxruntime.1.dylib" "${VST3_BIN}"
  sign_bin "${FW_DIR}/libonnxruntime.1.dylib"

  if [[ -x "${STAGE}/kuseu_ui_preview" ]]; then
    install_name_tool -change "${ORT_DEP}" "@executable_path/${BUNDLE_NAME}.vst3/Contents/Frameworks/libonnxruntime.1.dylib" "${STAGE}/kuseu_ui_preview" || true
  fi
fi

# 2. Strict otool -L relocatability gate: zero /opt/homebrew or /usr/local references allowed in VST3
BAD_DEPS="$(otool -L "${VST3_BIN}" | grep -E '(/opt/homebrew|/usr/local)' || true)"
if [[ -n "${BAD_DEPS}" ]]; then
  echo "ERROR: Non-relocatable external dylib reference remains in ${VST3_BIN}:"
  echo "${BAD_DEPS}"
  exit 1
fi
echo "✓ otool -L gate passed (100% self-contained VST3 bundle)"

# 3. Code-sign CLI, UI preview, and full VST3 bundle (deep & strict verify)
sign_bin "${STAGE}/kuseu-cli"
[[ -x "${STAGE}/kuseu_ui_preview" ]] && sign_bin "${STAGE}/kuseu_ui_preview"
if [[ -n "${SIGN_ID}" ]]; then
  codesign --force --deep --options runtime --timestamp --sign "${SIGN_ID}" "${STAGE}/${BUNDLE_NAME}.vst3"
else
  codesign --force --deep --sign - "${STAGE}/${BUNDLE_NAME}.vst3"
fi
codesign --verify --deep --strict --verbose=2 "${STAGE}/${BUNDLE_NAME}.vst3"

# Validate VST3 moduleinfo on the self-contained bundle
if [[ -x "build/bin/Release/moduleinfotool" ]]; then
  ./build/bin/Release/moduleinfotool -validate -path "${STAGE}/${BUNDLE_NAME}.vst3"
fi

# 4. Add 1-click portable install.sh into stage directory
cat > "${STAGE}/install.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
DIR="\$(cd "\$(dirname "\$0")" && pwd)"
mkdir -p "\$HOME/Library/Audio/Plug-Ins/VST3" "\$HOME/.local/bin"
rm -rf "\$HOME/Library/Audio/Plug-Ins/VST3/${BUNDLE_NAME}.vst3"
cp -R "\${DIR}/${BUNDLE_NAME}.vst3" "\$HOME/Library/Audio/Plug-Ins/VST3/"
cp "\${DIR}/kuseu-cli" "\$HOME/.local/bin/kuseu-cli"
chmod +x "\$HOME/.local/bin/kuseu-cli"
xattr -dr com.apple.quarantine "\$HOME/Library/Audio/Plug-Ins/VST3/${BUNDLE_NAME}.vst3" "\$HOME/.local/bin/kuseu-cli" 2>/dev/null || true
if [[ -f "\${DIR}/ku-seu-panel.amxd" ]]; then
  mkdir -p "\$HOME/Music/Ableton/User Library/Presets/Audio Effects/Max Audio Effect"
  cp "\${DIR}/ku-seu-panel.amxd" "\$HOME/Music/Ableton/User Library/Presets/Audio Effects/Max Audio Effect/"
fi
echo "✓ Installed ${BUNDLE_NAME}.vst3, kuseu-cli, and ku-seu-panel.amxd!"
EOF
chmod +x "${STAGE}/install.sh"

# 5. Create portable .tar.gz archive
ARCHIVE="${OUT_DIR}/${BUNDLE_NAME}-${TAG}-macos-arm64.tar.gz"
tar -czf "${ARCHIVE}" -C "${OUT_DIR}" "${BUNDLE_NAME}-${TAG}-macos-arm64"

# 6. Build native macOS .pkg installer (system-wide VST3 + CLI + Ableton M4L panel)
PKG_ROOT="${OUT_DIR}/pkg_root"
mkdir -p "${PKG_ROOT}/Library/Audio/Plug-Ins/VST3" \
         "${PKG_ROOT}/usr/local/bin" \
         "${PKG_ROOT}/Library/Application Support/ku-seu"
cp -R "${STAGE}/${BUNDLE_NAME}.vst3" "${PKG_ROOT}/Library/Audio/Plug-Ins/VST3/"
cp "${STAGE}/kuseu-cli" "${PKG_ROOT}/usr/local/bin/kuseu-cli"
[[ -f "${STAGE}/ku-seu-panel.amxd" ]] && cp "${STAGE}/ku-seu-panel.amxd" "${PKG_ROOT}/Library/Application Support/ku-seu/"

PKG_ID="com.kuseu.pkg.${BUNDLE_NAME}"
COMP_PKG="${OUT_DIR}/${BUNDLE_NAME}-component.pkg"
FINAL_PKG="${OUT_DIR}/${BUNDLE_NAME}-${TAG}-macos-arm64.pkg"

pkgbuild \
  --root "${PKG_ROOT}" \
  --identifier "${PKG_ID}" \
  --version "${VERSION}" \
  --install-location "/" \
  "${COMP_PKG}"

if [[ -n "${INSTALLER_SIGN_ID}" ]]; then
  productbuild --package "${COMP_PKG}" --sign "${INSTALLER_SIGN_ID}" "${FINAL_PKG}"
else
  productbuild --package "${COMP_PKG}" "${FINAL_PKG}"
fi
rm -f "${COMP_PKG}"
rm -rf "${PKG_ROOT}"

# 7. Generate SHA256SUMS.txt
(cd "${OUT_DIR}" && shasum -a 256 "$(basename "${FINAL_PKG}")" "$(basename "${ARCHIVE}")" > SHA256SUMS.txt)
cat "${OUT_DIR}/SHA256SUMS.txt"
