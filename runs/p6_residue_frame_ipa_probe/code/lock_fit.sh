#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
sha256sum code/{batch6,data6,model6,fit6,gate6,launch6,device6,safety}.py code/{env,fit,gpu}.sh >code/FIT.sha256
