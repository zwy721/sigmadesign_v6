#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
"$PY" -Bu code/inputs_c.py
"$PY" -Bu code/card.py
