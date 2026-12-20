#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env72.sh"
cd "$R"
exec >>logs/release.log 2>&1
echo "Awaiting verified stage 3 archive. $(date -Is)"
while test ! -s ARTIFACTS.sha256; do
    test ! -f STOP.json
    sleep 30
done
test ! -e STOP.json
test -s DONE_3.json
test ! -e "$BIG/PUSHED"
test "$(sha256sum code/publish.sh | cut -d' ' -f1)" = "dc71e2f4298fd7617b9ef758f3765550e539b3d6c3838e6db3f38aea9d0b770f"
sha256sum --quiet -c NEXT_CODE.sha256
sha256sum --quiet -c CPU_CODE.sha256
sha256sum --quiet -c ARTIFACTS.sha256
exec bash code/publish.sh
