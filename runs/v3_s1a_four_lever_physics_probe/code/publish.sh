#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
"$PY" -B code/publish.py "$1"
