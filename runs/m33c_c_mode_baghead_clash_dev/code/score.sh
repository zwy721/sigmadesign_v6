#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
"$PY" -Bu code/evaluate_c.py
