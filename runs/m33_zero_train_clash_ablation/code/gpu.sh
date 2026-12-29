#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
"$PY" -Bu code/inputs33.py
"$PY" -Bu code/launcher33.py
