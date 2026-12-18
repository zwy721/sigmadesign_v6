#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
while ! test -e "$JOB/acceleration/JOINED"; do
    if test -e "$JOB/acceleration/PROBE_EXIT_CODE"; then exit 0; fi
    sleep 30
done
exec bash "$JOB/code/finish.sh"
