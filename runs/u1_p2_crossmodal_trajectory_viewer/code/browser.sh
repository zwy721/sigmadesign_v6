#!/usr/bin/env bash
# Run on a CPU with a local Playwright + Chromium installation. No web server.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .work
export CUDA_VISIBLE_DEVICES="" TMPDIR="$PWD/.work"
# Use the workstation's preinstalled tools if present.
if [[ -r /tmp/lcm-r3c-browser/playwright/driver/package/index.js ]]; then
    export PW_DIR=/tmp/lcm-r3c-browser/playwright/driver/package
    export PLAYWRIGHT_BROWSERS_PATH=/tmp/lcm-r3c-browsers
    export LD_LIBRARY_PATH="/tmp/lcm-r3c-libs/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
fi
fonts=(/tmp/sigma5_vis.*/fonts/usr/share/fonts/truetype/wqy)
if [[ -d "${fonts[0]}" ]]; then
    printf '<fontconfig><include>/etc/fonts/fonts.conf</include><dir>%s</dir><cachedir>%s</cachedir></fontconfig>\n' "${fonts[0]}" "$PWD/.work/fonts" >.work/fonts.conf
    export FONTCONFIG_FILE="$PWD/.work/fonts.conf"
fi
node code/browser.cjs
