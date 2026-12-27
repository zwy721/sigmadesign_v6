#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
while ! test -s "$BIG/complete.json"; do
    tmux has-session -t '=p6_blind_123'
    if compgen -G 'STOP*.json' >/dev/null; then exit 1; fi
    sleep 60
done
sha256sum --quiet -c code/CPU.sha256
bash code/finish.sh
