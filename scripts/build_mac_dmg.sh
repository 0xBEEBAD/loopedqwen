#!/usr/bin/env bash
# Builds a self-contained macOS `.dmg` installer (`Looped-Qwen3.8-Mac-Installer.dmg`)
# bundling:
#   - `Install Looped Qwen3.8.command` (double-clickable Terminal installer)
#   - `liblooped_qwen38.dylib` (prebuilt mlx-serve v26.11.4+ plugin with LoopCD + MTP)
#   - `install_mac.sh` & `export_mlx_serve_pack.py`
#   - `README.txt`
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DMG="${1:-$REPO_ROOT/Looped-Qwen3.8-Mac-Installer.dmg}"
DYLIB="$REPO_ROOT/plugins/looped_qwen38/zig-out/lib/liblooped_qwen38.dylib"

if [[ ! -f "$DYLIB" ]]; then
  echo "ERROR: $DYLIB not found. Run ./plugins/looped_qwen38/build_from_source.sh first." >&2
  exit 1
fi

STAGE="$(mktemp -d -t looped_qwen_dmg.XXXXXX)"
trap 'rm -rf "$STAGE"' EXIT

VOL_NAME="Looped Qwen3.8 Installer"
APP_DIR="$STAGE/$VOL_NAME"
mkdir -p "$APP_DIR"

cp "$REPO_ROOT/install_mac.sh" "$APP_DIR/install_mac.sh"
cp "$REPO_ROOT/scripts/export_mlx_serve_pack.py" "$APP_DIR/export_mlx_serve_pack.py"
cp "$DYLIB" "$APP_DIR/liblooped_qwen38.dylib"
chmod +x "$APP_DIR/install_mac.sh" "$APP_DIR/liblooped_qwen38.dylib"

cat > "$APP_DIR/Install Looped Qwen3.8.command" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
xattr -cr "$HERE" 2>/dev/null || true
echo ""
bash "$HERE/install_mac.sh" "$@"
EOF
chmod +x "$APP_DIR/Install Looped Qwen3.8.command"

cat > "$APP_DIR/README.txt" <<'EOF'
Looped Qwen3.8-27B — Apple Silicon Installer
=============================================

Quickest Start (Terminal — zero Gatekeeper prompts):
  curl -fsSL https://raw.githubusercontent.com/jasontitus/loopedqwen/main/install_mac.sh | bash

Using this Disk Image (.dmg):
  1. Double-click "Install Looped Qwen3.8.command".
     (If macOS Gatekeeper warns about an unsigned download, either run:
        xattr -cr "/Volumes/Looped Qwen3.8 Installer"
      or right-click "Install Looped Qwen3.8.command" -> Open.)
  2. The installer automatically:
     - Installs mlx-serve v26.11.4+ (if not already installed)
     - Installs & verifies liblooped_qwen38.dylib (T=3 + LoopCD + BF16 MTP)
     - Picks 4-bit (~15 GB, <48 GB RAM) or 8-bit (~29 GB, >=48 GB RAM) Qwen3.8-27B
     - Downloads the 240 MB v3.1 Looped adapter + 810 MB BF16 MTP drafter
     - Exports ~/.mlx-serve/models/Looped-Qwen3.8-27B and launches http://127.0.0.1:8080

GitHub: https://github.com/jasontitus/loopedqwen
Weights: https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B
EOF

rm -f "$OUT_DMG"
hdiutil create \
  -volname "$VOL_NAME" \
  -srcfolder "$APP_DIR" \
  -ov \
  -format UDZO \
  "$OUT_DMG" >/dev/null

echo "Built macOS installer disk image: $OUT_DMG ($(du -h "$OUT_DMG" | awk '{print $1}'))"
