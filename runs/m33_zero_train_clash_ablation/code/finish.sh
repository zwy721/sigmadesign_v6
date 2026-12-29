#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
"$PY" -Bu code/final33.py
"$PY" -Bu code/tables33.py
sha256sum -c ARTIFACTS.sha256
